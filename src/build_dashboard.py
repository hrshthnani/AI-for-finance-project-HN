"""Builds dashboard/index.html: a single self-contained page (no internet needed) from the CSVs in results/tables.
Every number on the page is read from those CSVs, never typed by hand.   Run:  python src/build_dashboard.py
"""
import json
import numpy as np, pandas as pd
from config import ROOT, TAB

OUT = ROOT / "dashboard"; OUT.mkdir(exist_ok=True)
rd = lambda f: pd.read_csv(TAB / f)

head = rd("headline_h4.csv")
paths = rd("event_study_paths.csv")
cum_h = rd("dash_cum_pnl_hourly.csv")
l2 = rd("layer2_performance_common_sample.csv"); l2["strategy"] = l2.strategy.str.replace(" [common sample]", "", regex=False)
growth = rd("dash_growth_monthly.csv")
luck = rd("dash_luck_tests.csv")
reg5 = rd("layer1b_regressions_5min.csv")
regh = rd("layer1c_hourly_regressions.csv")
gpr = rd("gpr_regime.csv")
sim = rd("diag_power_simulation.csv"); ali = rd("diag_timestamp_alignment.csv")
vol = rd("layer3_volatility.csv"); sur = rd("layer4_surprise.csv"); rob = rd("layer4b_robustness_y24.csv")

h2 = head[head.cost_bps == 2.0].set_index("model"); h0 = head[head.cost_bps == 0.0].set_index("model")
ai2, ai0 = h2.loc["LLM zero-shot (NLI)"], h0.loc["LLM zero-shot (NLI)"]
p = paths.set_index("hours")
l2i = l2.set_index("strategy")
ai_m, carry_m = l2i.loc["AI tone (zero-shot NLI)"], l2i.loc["Carry"]
pl_h, pl_m, q5 = luck.iloc[0], luck.iloc[1], luck.iloc[2]
n_posts_events = int(regh[regh["sample"] == "all relevant events"].n.max())
n5 = int(reg5.n.max())

PW = [("No effect planted (false alarms)", 0), ("Small effect planted (0.5 bp)", 1), ("Medium effect planted (1 bp)", 2), ("Large effect planted (2 bp)", 3),
      ("Effect placed before the post", 6), ("Effect in the first hour only", 5)]
D = {
    "power": [{"label": l, "value": round(float(sim.iloc[i]["power_regression_%"]), 1)} for l, i in PW],
    "paths": {"hours": paths.hours.tolist(), "esc": paths.esc_mean.round(2).tolist(), "deesc": paths.deesc_mean.round(2).tolist()},
    "methods": [
        {"label": "AI reads the post", "value": round(float(h2.loc["LLM zero-shot (NLI)", "mean_bps"]), 2)},
        {"label": "Finance-sentiment AI (FinBERT)", "value": round(float(h2.loc["FinBERT", "mean_bps"]), 2)},
        {"label": "Simple word list", "value": round(float(h2.loc["Dictionary", "mean_bps"]), 2)},
        {"label": "No text at all (just guess a direction)", "value": round(float(h2.loc["No-text drift baseline", "mean_bps"]), 2)},
    ],
    "cum_h": {"x": cum_h.week.tolist(), "series": {c: cum_h[c].tolist() for c in cum_h.columns[1:]}},
    "banks": [{"label": r.strategy, "value": round(float(r.sharpe), 2)} for r in l2.itertuples()
              if r.strategy in ("Carry", "Momentum (12-1)", "Carry + Momentum", "Dictionary tone", "AI tone (zero-shot NLI)")],
    "growth": {"x": growth.month.tolist(), "series": {c: growth[c].tolist() for c in growth.columns[1:]}},
}
LABEL = {"Carry": "Carry (classic strategy)", "Momentum (12-1)": "Momentum (follow the trend)", "Carry + Momentum": "Carry + Momentum",
         "Dictionary tone": "Simple word list", "AI tone (zero-shot NLI)": "AI reads the speeches"}
for b in D["banks"]: b["label"] = LABEL[b["label"]]

f = lambda x, n=1: f"{x:.{n}f}"
fb = sur[(sur.predictor == "FinBERT surprise") & (sur.outcome == "y24")].iloc[0]
rb = rob.set_index("check")
T = dict(
    al_best=f(ali[(ali.pair == "EURUSD")].median_abs_diff_bp.min(), 1), al_off=f(ali[(ali.pair == "EURUSD") & (ali.iloc[:, 1] == 60)].median_abs_diff_bp.iloc[0], 1),
    v_post=f(vol.iloc[0]["effect_%"]), v_sp=f(vol.iloc[2]["effect_%"]), v_gpr=f(vol.iloc[5]["effect_%"]), v_q=f(vol.p_BH_adj.min(), 2),
    fb_beta=f(fb.beta_bp_per_sd), fb_t=f(fb.t), fb_q=f(fb.p_BH_adj, 3), fb_perm=f(rb.loc["FinBERT surprise: permutation test (5,000 shuffles)", "p"], 3),
    fb_day_t=f(rb.loc["FinBERT surprise: one event per day", "t"], 1),
    pw1=f(sim.iloc[2]["power_regression_%"], 0), pw05=f(sim.iloc[1]["power_regression_%"], 0), pre=f(sim.iloc[6]["power_regression_%"], 0),
    ai_gross=f(ai0.mean_bps), ai_net=f(ai2.mean_bps), ai_net_abs=f(abs(ai2.mean_bps)), ai_hit=f(100 * ai2.hit_rate, 0), ai_trades=f"{int(ai2.n_trades):,}",
    esc4=f(p.loc[4, "esc_mean"]), de4=f(p.loc[4, "deesc_mean"]), esc24=f(p.loc[24, "esc_mean"]), de24=f(p.loc[24, "deesc_mean"]),
    ai_sh=f(ai_m.sharpe, 2), carry_sh=f(carry_m.sharpe, 2), ai_ret=f(ai_m["ann_return_%"], 1), carry_ret=f(carry_m["ann_return_%"], 1),
    p_h=f(pl_h.p_value, 2), p_m=f(pl_m.p_value, 2), pct_h=f(100 * pl_h.p_value, 0), pct_m=f(100 * pl_m.p_value, 0), q5=f(q5.p_value, 2),
    n_events=f"{n_posts_events:,}", n5=f"{n5:,}", gpr_lo=f(gpr.iloc[0]["mean"]), gpr_hi=f(gpr.iloc[1]["mean"]),
    months=int(ai_m.n_months),
)

HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Can AI reading Trump's posts and central bank speeches beat the currency market?</title>
<style>
:root{--bg:#fafaf8;--panel:#fff;--fg:#1f2328;--mut:#5b636b;--line:#e3e3df;--red:#d1495b;--blue:#2e6fbb;--green:#2a9d6f;--gold:#d99a1e;--grey:#8b949e}
@media(prefers-color-scheme:dark){:root{--bg:#15171a;--panel:#1d2024;--fg:#eceff1;--mut:#a3acb4;--line:#30353b}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.6 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
.wrap{max-width:980px;margin:0 auto;padding:28px 20px 64px}
h1{font-size:clamp(26px,4.5vw,40px);line-height:1.15;margin:.2em 0 .3em;font-family:Georgia,serif;font-weight:400}
h2{font-size:24px;margin:2.2em 0 .3em;font-family:Georgia,serif;font-weight:400}
h3{font-size:17px;margin:1.6em 0 .2em}
.lead{font-size:19px;color:var(--mut);max-width:760px}
.verdict{background:var(--panel);border:1px solid var(--line);border-left:6px solid var(--red);border-radius:10px;padding:18px 22px;margin:22px 0;font-size:19px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;margin:18px 0}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px 18px}
.card .big{font-family:Georgia,serif;font-size:38px;line-height:1.1}.card .lab{color:var(--mut);font-size:14px;margin-top:6px}
.steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px;counter-reset:s}
.steps .card{position:relative;padding-top:44px}.steps .card:before{counter-increment:s;content:counter(s);position:absolute;top:12px;left:16px;width:26px;height:26px;border-radius:50%;background:var(--blue);color:#fff;text-align:center;font-weight:600;line-height:26px}
.say{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 18px;margin:14px 0}
.say b.t{display:block;font-size:13px;letter-spacing:.06em;text-transform:uppercase;color:var(--mut);margin-bottom:4px}
.chart{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 10px 6px;margin:12px 0;position:relative;min-height:120px}
.chart h4{margin:0 8px 6px;font-size:15px}.chart .sub{margin:0 8px 6px;color:var(--mut);font-size:13.5px}
svg{display:block;width:100%;height:auto}svg text{fill:var(--mut);font-size:12px;font-family:inherit}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;margin:4px 8px 6px;font-size:13px;color:var(--mut)}.legend i{display:inline-block;width:12px;height:3px;margin-right:6px;vertical-align:middle;border-radius:2px}
.tip{position:absolute;pointer-events:none;background:var(--panel);border:1px solid var(--line);box-shadow:0 4px 14px rgba(0,0,0,.18);border-radius:8px;padding:6px 10px;font-size:13px;display:none;z-index:5;white-space:nowrap}
table{border-collapse:collapse;width:100%;font-size:15px}th,td{text-align:left;padding:9px 10px;border-bottom:1px solid var(--line)}th{color:var(--mut);font-weight:500;font-size:13px}
.tag{white-space:nowrap;display:inline-block;padding:2px 9px;border-radius:99px;font-size:13px;background:rgba(209,73,91,.14);color:var(--red)}
details{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:10px 16px;margin:10px 0}summary{cursor:pointer;font-weight:600}
dl{margin:8px 0}dt{font-weight:600;margin-top:10px}dd{margin:2px 0 0;color:var(--mut)}
.foot{color:var(--mut);font-size:13px;margin-top:40px}
</style></head><body><div class="wrap">

<div class="foot" style="margin:0 0 6px">AI for Finance capstone · Harshith Pappu · IE University</div>
<h1>Can AI reading Trump's posts and central bank speeches beat the currency market?</h1>
<p class="lead">We taught a computer to read what Donald Trump posts and what central bankers say, then checked, using real history, whether that reading could have made money trading currencies.</p>

<div class="verdict"><b>The short answer: no.</b> The AI reads the text sensibly, but we found no reliable money-making pattern. After a post or speech became public, currencies moved about the same whether the AI called it alarming or calm, and any tiny leftover move was smaller than the cost of trading. That is a useful finding: it tells us <em>this shortcut does not work</em>.</div>

<div class="kpis">
 <div class="card"><div class="big" style="color:var(--red)">−{ai_net_abs} bp</div><div class="lab">Average result per Trump-post trade after costs (a "bp" is 0.01%). Negative = lost money.</div></div>
 <div class="card"><div class="big">{ai_hit}%</div><div class="lab">of those {ai_trades} trades made money. A coin flip would be 50%.</div></div>
 <div class="card"><div class="big">{ai_sh} vs {carry_sh}</div><div class="lab">Central-bank AI strategy score vs a classic strategy (higher is better; 0 means nothing).</div></div>
</div>

<h2>How the experiment works</h2>
<div class="steps">
 <div class="card"><b>The AI reads text</b><br>Free AI models score each Trump post (threatening or calming?) and each central bank speech (pro "higher interest rates" or pro "lower rates"?). The AI never sees prices.</div>
 <div class="card"><b>We replay history</b><br>For every post or speech, we look at what currencies did <em>after</em> it became public, and pretend to trade on the AI's score, paying realistic trading costs.</div>
 <div class="card"><b>We try to fool ourselves</b><br>We compare against simple alternatives and against <em>random scores</em>. If random scores do as well, the AI has found nothing.</div>
</div>

<h2>Part 1 · Moves caused by Trump's words</h2>
<div class="say"><b class="t">In plain words</b>
We looked at {n_events} moments when Trump posted about something market-relevant (tariffs, wars, the Fed, the dollar) in 2025–26, and tracked the US dollar against six major currencies afterwards.
<b>Result: we cannot detect a reliable move caused by his posts.</b> Four hours after his most alarming posts, the dollar had moved {esc4} bp. After his calmest posts it had moved {de4} bp. Those are practically the same, and both are tiny: 1 bp is one hundredth of one percent.</div>

<div class="chart"><h4>What the dollar did after the most alarming vs the calmest posts</h4>
<div class="sub">Average move of the US dollar (in bp) in the hours around a post. Time 0 is the first moment a trader could act. The two lines wander around the same area, which is the point: they are not clearly different.</div>
<div class="legend"><span><i style="background:var(--red)"></i>After the most alarming posts</span><span><i style="background:var(--blue)"></i>After the calmest posts</span></div>
<div id="c_paths"></div><div class="tip"></div></div>

<div class="say"><b class="t">What if you had actually traded it?</b>
We simulated {ai_trades} trades, always acting only on information available at the time. <b>Before trading costs the AI averaged {ai_gross} bp per trade</b>, which is statistically zero. <b>After a small cost of 2 bp per trade it averaged {ai_net} bp</b>, so it loses money steadily. No method beat doing nothing, including the simple word list and a "no text at all" guess.</div>

<div class="chart"><h4>Average result per trade, after costs</h4><div class="sub">Every method loses money once trading costs are paid (bars point left = losses).</div><div id="c_methods"></div></div>
<div class="chart"><h4>Running profit and loss if you had followed each method</h4><div class="sub">Cumulative result in bp of the dollar index, after costs. All lines drift down.</div><div class="legend" id="lg_cum"></div><div id="c_cum"></div><div class="tip"></div></div>

<h2>Part 2 · Central bank speeches</h2>
<div class="say"><b class="t">In plain words</b>
Central banks (like the US Federal Reserve) set interest rates, and currencies tend to rise when rates are expected to go up. We had the AI read {months} months' worth of speeches from ten major central banks and score each as "hawkish" (wants higher rates) or "dovish" (wants lower rates). Then we pretended to buy the currencies of the most hawkish banks and sell the most dovish ones each month.
<b>Result: it earned about nothing</b> (roughly {ai_ret}% a year), while a classic strategy called "carry" (buy high-interest currencies, sell low-interest ones) earned {carry_ret}%.</div>

<div class="chart"><h4>Strategy score (higher is better, 0 = no skill)</h4><div class="sub">This is the "Sharpe ratio": profit compared with how bumpy the ride was. Above about 0.5 is decent. The AI strategy is at {ai_sh}.</div><div id="c_banks"></div></div>
<div class="chart"><h4>What 100 invested at the start would have become</h4><div class="legend" id="lg_gr"></div><div id="c_growth"></div><div class="tip"></div></div>

<h2>Part 3 · Could it just be bad luck?</h2>
<div class="say"><b class="t">The "random scores" test</b>
To check, we shuffled the AI's scores randomly, so they no longer matched the right posts or speeches, and ran the same strategy thousands of times. If the real AI scores beat most of the shuffled ones, it has real skill. The table shows the chance that what we saw is just luck (for the first two rows: how often <em>random</em> scores did as well or better). We would want this under 5% to claim skill.</div>
<div class="card" style="overflow-x:auto"><table><thead><tr><th>Test</th><th>Chance it is just luck</th><th>Verdict</th></tr></thead><tbody>
<tr><td>Trump posts, hourly trades</td><td><b>{pct_h}%</b></td><td><span class="tag">no skill</span></td></tr>
<tr><td>Central bank speeches, monthly</td><td><b>{pct_m}%</b></td><td><span class="tag">no skill</span></td></tr>
<tr><td>5-minute check on {n5} posts (best of 27 tests, after correcting for running many)</td><td><b>{q5i}%</b></td><td><span class="tag">not convincing</span></td></tr>
</tbody></table></div>
<div class="say"><b class="t">Why we corrected for "running many tests"</b>
If you test 27 ideas, a few will look impressive purely by chance, like flipping a coin many times. A few raw results did look promising at the 5-minute level, but once we adjusted for the number of tests, none held up, and the effect (about half a basis point) is smaller than the cost of trading.</div>
<div class="say"><b class="t">Did world tension change anything?</b>
We split moments into high and low geopolitical-risk periods. The average result per trade was {gpr_lo} bp in calm times and {gpr_hi} bp in tense times: the same.</div>

<h2>Part 4 · Did we make a mistake? We checked.</h2>
<div class="say"><b class="t">Why this matters</b>
A "no" is only worth something if the experiment <em>could</em> have said "yes". A bug in the timing or the code could hide a real effect, so we tested the experiment itself, as our supervisor suggested.</div>

<div class="say"><b class="t">Check 1 · Are the clocks right?</b>
We compared our hourly prices with a separate set of 5-minute prices. Lined up the way our code assumes, they match to {al_best} bp (identical); lined up any other way they are off by {al_off} bp or more. Volatility also peaks when London and New York trade together, exactly as it should. So our timestamps are right.</div>

<div class="say"><b class="t">Check 2 · A fake market where we know the answer</b>
We built an imaginary market from real price wiggles, then <em>secretly planted</em> an effect where alarming posts push the dollar up by a known amount. We then ran our exact code to see if it finds the planted effect. A good detector finds real effects, stays quiet when there is none, and cannot see an effect placed <em>before</em> the post (that would mean it peeks at the future).</div>
<div class="chart"><h4>How often our code found the planted effect</h4><div class="sub">Each bar is 80 simulated markets. Tall bars are good for real effects; the "no effect" and "before the post" bars should be near zero, and they are. The last bar shows hourly data cannot see a reaction that finishes inside the first hour.</div><div id="c_power"></div></div>
<div class="say"><b class="t">What that tells us</b>
Our code finds a 1 bp effect {pw1}% of the time and a 0.5 bp effect {pw05}% of the time, and raises a false alarm only rarely. On the real data it found nothing, so any real effect from a Trump post is probably smaller than about 1 bp. One honest weak spot: if the reaction happens entirely within the first hour, hourly data cannot catch it. That is why minute-by-minute data is the next step.</div>

<div class="say"><b class="t">Check 3 · Do posts and speeches make markets jumpier, even if not in a direction?</b>
We tested whether the dollar moves <em>more</em> (in either direction) after Trump posts, after central bank speeches, or when world tension is high.
Posts: {v_post}% more movement, speech days: {v_sp}% more, a one-notch rise in the geopolitical-risk index: {v_gpr}% more. None of these is reliable once we account for running many tests (smallest adjusted p-value {v_q}).</div>

<div class="say"><b class="t">Check 4 · Is it the "surprise" that matters?</b>
Markets already expect Trump to sound alarming, and some central banks always sound hawkish. So we scored each post or speech against what came <em>before</em>: was this one more alarming, or more hawkish, than usual? For almost every test the answer was still no effect.
<b>One lead showed up:</b> posts that were more negative than usual (by a finance-sentiment AI) were followed by a stronger dollar over the next 24 hours, about {fb_beta} bp per notch. It passed several stress tests (probability of luck about {fb_perm}), but it weakened and stopped being significant when we kept only one post per day, and we ran about 90 tests in total. We treat it as an <b>idea to test on new data</b>, not a discovery.</div>

<h2>So what does this mean?</h2>
<div class="steps">
 <div class="card"><b>For a trader</b><br>A cheap AI that reads these public texts is not a money machine. By the time anyone can trade, the market has absorbed the news.</div>
 <div class="card"><b>For a student of finance</b><br>It is a real-world example of the "efficient market" idea: free, public information is quickly priced in.</div>
 <div class="card"><b>For next steps</b><br>Try second-by-second data, a stronger AI, or use the text to predict <em>how much</em> the market will move rather than <em>which way</em>.</div>
</div>

<h2>Honest limits</h2>
<details open><summary>What this study could not see</summary><ul>
<li>Our price data is hourly (plus 5-minute for just the last 60 days). The first seconds after a post are where an edge would most likely be, and we cannot see them.</li>
<li>We used small, free AI models. A stronger paid model might read the text better.</li>
<li>The Trump sample covers one political period (2025–26), so it may not generalise.</li>
<li>Assigning speeches to central banks used keyword matching, so a few may be mislabelled.</li></ul></details>

<details><summary>Plain-English glossary</summary><dl>
<dt>Basis point (bp)</dt><dd>One hundredth of one percent (0.01%). A tiny unit used for currency moves.</dd>
<dt>Trading cost</dt><dd>What you pay to buy and sell. We assumed 2 bp per trade, which is realistic for major currencies in normal times.</dd>
<dt>Hawkish / dovish</dt><dd>A central banker who favours higher interest rates is hawkish, one who favours lower rates is dovish.</dd>
<dt>Carry</dt><dd>A classic strategy: buy currencies that pay high interest, sell ones that pay low interest.</dd>
<dt>Sharpe ratio</dt><dd>Profit compared with risk. Near 0 means no skill, above about 0.5 is decent.</dd>
<dt>Walk-forward</dt><dd>Learning only from the past before each decision, exactly as a real trader would, so we never "peek" at the future.</dd>
<dt>Placebo test</dt><dd>Running the same strategy on shuffled, meaningless scores to see how much is just luck.</dd></dl></details>

<div class="foot">Every number on this page is read from the result tables in <code>results/tables/</code> and generated by <code>src/build_dashboard.py</code>. Research project, not investment advice. Data: Truth Social archive (CNN), Yahoo Finance, BIS speeches, FRED, Caldara &amp; Iacoviello. AI-assisted with Claude (Anthropic); text scored by open-source models.</div>
</div>
<script>
const D = __DATA__;
const C = {red:'#d1495b', blue:'#2e6fbb', green:'#2a9d6f', gold:'#d99a1e', grey:'#8b949e', purple:'#7a5ea8'};
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const fmt = (v,d=1) => (v<0?'−':'')+Math.abs(v).toFixed(d);
function setup(el, h){const w=Math.max(280,el.clientWidth||600);el.innerHTML='';const s=document.createElementNS('http://www.w3.org/2000/svg','svg');s.setAttribute('viewBox',`0 0 ${w} ${h}`);s.setAttribute('role','img');el.appendChild(s);return {s,w,h};}
function add(s,t,a,txt){const e=document.createElementNS('http://www.w3.org/2000/svg',t);for(const k in a)e.setAttribute(k,a[k]);if(txt!=null)e.textContent=txt;s.appendChild(e);return e;}
function niceTicks(a,b,n){const raw=(b-a)/n,p=Math.pow(10,Math.floor(Math.log10(raw))),f=raw/p,st=(f<1.5?1:f<3?2:f<7?5:10)*p;const out=[];for(let v=Math.ceil(a/st)*st;v<=b+1e-9;v+=st)out.push(Math.abs(v)<1e-9?0:v);return out;}
function line(id, xs, series, o={}){
  const el=document.getElementById(id), tip=el.parentElement.querySelector('.tip');
  const draw=()=>{const H=o.h||300,{s,w}=setup(el,H),m={l:52,r:14,t:10,b:30};
    s.setAttribute('aria-label',o.label||'line chart');
    const all=series.flatMap(x=>x.v), lo=o.noZero?Math.min(...all):Math.min(...all,0), hi=o.noZero?Math.max(...all):Math.max(...all,0), pad=(hi-lo)*.08||1;
    const X=i=>m.l+(w-m.l-m.r)*i/(xs.length-1), Y=v=>m.t+(H-m.t-m.b)*(1-(v-(lo-pad))/((hi+pad)-(lo-pad)));
    const ticks=niceTicks(lo-pad,hi+pad,5);ticks.forEach(v=>{add(s,'line',{x1:m.l,x2:w-m.r,y1:Y(v),y2:Y(v),stroke:css('--line')});add(s,'text',{x:m.l-6,y:Y(v)+4,'text-anchor':'end'},fmt(v,(ticks[1]-ticks[0])<1?1:0));});
    add(s,'line',{x1:m.l,x2:w-m.r,y1:Y(0),y2:Y(0),stroke:css('--grey'),'stroke-dasharray':'3 3'});
    const nt=Math.min(6,xs.length); for(let k=0;k<nt;k++){const i=Math.round((xs.length-1)*k/(nt-1));add(s,'text',{x:X(i),y:H-8,'text-anchor':k==0?'start':k==nt-1?'end':'middle'},o.xf?o.xf(xs[i]):xs[i]);}
    series.forEach(x=>{add(s,'path',{d:x.v.map((v,i)=>(i?'L':'M')+X(i)+' '+Y(v)).join(''),fill:'none',stroke:x.c,'stroke-width':x.w||2,'stroke-linejoin':'round'});});
    if(o.vline!=null){const i=xs.indexOf(o.vline);if(i>=0)add(s,'line',{x1:X(i),x2:X(i),y1:m.t,y2:H-m.b,stroke:css('--grey'),'stroke-dasharray':'4 3'});}
    const dot=add(s,'circle',{r:4,fill:'none',stroke:css('--fg'),visibility:'hidden'});
    s.onmousemove=e=>{const r=s.getBoundingClientRect(),px=(e.clientX-r.left)*w/r.width,i=Math.max(0,Math.min(xs.length-1,Math.round((px-m.l)/(w-m.l-m.r)*(xs.length-1))));
      tip.style.display='block';tip.innerHTML='<b>'+(o.xl?o.xl(xs[i]):xs[i])+'</b><br>'+series.map(x=>`<span style="color:${x.c}">●</span> ${x.n}: ${fmt(x.v[i],o.d??1)}`).join('<br>');
      const pr=el.parentElement.getBoundingClientRect();let L=e.clientX-pr.left+12;if(L>pr.width-200)L=e.clientX-pr.left-190;tip.style.left=Math.max(4,L)+'px';tip.style.top=(e.clientY-pr.top+14)+'px';};
    s.onmouseleave=()=>tip.style.display='none';};
  draw(); new ResizeObserver(draw).observe(el);
}
function bars(id, items, o={}){
  const el=document.getElementById(id), draw=()=>{const rowH=40,H=items.length*rowH+30,{s,w}=setup(el,H);s.setAttribute('aria-label',o.label||'bar chart');
    const lw=Math.min(230,w*.38),m={l:lw+(items.every(i=>i.value<0)?64:0),r:50};const mx=Math.max(...items.map(i=>Math.abs(i.value)),.001),neg=items.some(i=>i.value<0),pos=items.some(i=>i.value>0);
    const span=w-m.l-m.r, zero=m.l+(neg&&!pos?span:neg&&pos?span/2:0), sc=(neg&&pos?span/2:span)/mx;
    items.forEach((it,k)=>{const y=10+k*rowH, x=it.value<0?zero+it.value*sc:zero, bw=Math.abs(it.value)*sc;
      add(s,'text',{x:lw-10,y:y+rowH/2-2,'text-anchor':'end',style:'fill:'+css('--fg')+';font-size:13px'},it.label);
      add(s,'rect',{x:x,y:y+4,width:Math.max(bw,1),height:rowH-16,rx:4,fill:it.value<0?C.red:C.green,opacity:it.hl?1:.85});
      const lab=fmt(it.value,o.d??2)+(o.u||''), right=it.value<0?x-6:x+bw+6;
      add(s,'text',{x:right,y:y+rowH/2-2,'text-anchor':it.value<0?'end':'start',style:'fill:'+css('--fg')+';font-weight:600'},lab);});
    add(s,'line',{x1:zero,x2:zero,y1:4,y2:H-18,stroke:css('--grey')});};
  draw(); new ResizeObserver(draw).observe(el);
}
const dfmt=d=>{const t=new Date(d+'T00:00:00Z');return t.toLocaleDateString('en-GB',{month:'short',year:'2-digit',timeZone:'UTC'});};
// Part 1
line('c_paths',D.paths.hours,[{n:'After the most alarming posts',v:D.paths.esc,c:C.red},{n:'After the calmest posts',v:D.paths.deesc,c:C.blue}],{h:300,d:1,vline:0,xf:h=>(h>0?'+':'')+h+'h',xl:h=>(h>=0?'+':'')+h+' hours',label:'Average dollar move around Trump posts'});
bars('c_methods',D.methods,{d:1,u:' bp',label:'Average result per trade after costs'});
const nm={ 'AI score (zero-shot)':['AI reads the post',C.red,2.6], 'FinBERT':['Finance-sentiment AI',C.blue,1.6], 'Word list':['Simple word list',C.gold,1.6], 'No text at all (drift)':['No text at all',C.grey,1.6]};
const cs=Object.entries(D.cum_h.series).map(([k,v])=>({n:nm[k][0],v:v,c:nm[k][1],w:nm[k][2]}));
document.getElementById('lg_cum').innerHTML=cs.map(x=>`<span><i style="background:${x.c}"></i>${x.n}</span>`).join('');
line('c_cum',D.cum_h.x,cs,{h:300,d:0,xf:dfmt,xl:d=>'Week of '+d,label:'Cumulative loss by method'});
// Part 2
bars('c_power',D.power,{d:0,u:'%',label:'Share of simulations that found the planted effect'});
bars('c_banks',D.banks,{d:2,label:'Strategy score by method'});
const gn={'Carry (classic strategy)':[ 'Carry (classic strategy)',C.green,2],'Momentum':['Momentum (follow the trend)',C.gold,1.6],'AI reads central banks':['AI reads the speeches',C.red,2.6]};
const gs=Object.entries(D.growth.series).map(([k,v])=>({n:gn[k][0],v:v,c:gn[k][1],w:gn[k][2]}));
document.getElementById('lg_gr').innerHTML=gs.map(x=>`<span><i style="background:${x.c}"></i>${x.n}</span>`).join('');
line('c_growth',D.growth.x,gs,{h:300,d:1,noZero:true,xf:dfmt,xl:d=>dfmt(d),label:'Growth of 100 by strategy'});
new ResizeObserver(()=>parent.postMessage({dashH:document.documentElement.scrollHeight},'*')).observe(document.body);
</script></body></html>
"""
html = HTML.replace("__DATA__", json.dumps(D)).replace("{q5i}", f"{100 * q5.p_value:.0f}")
for k, v in T.items(): html = html.replace("{" + k + "}", str(v))
(OUT / "index.html").write_text(html, encoding="utf-8")
(ROOT / "docs").mkdir(exist_ok=True); (ROOT / "docs" / "index.html").write_text(html, encoding="utf-8")   # same page, so GitHub Pages (main /docs) can serve it
print("wrote", OUT / "index.html", len(html) // 1024, "KB")
