"""Step 2: label text with FREE open-source models (CPU). Outputs are cached in data/labels/ so that
downstream steps never need to re-run the models (reproducibility).

  python src/label_text.py truth   # Trump posts  -> data/labels/truth_labels.csv.gz
  python src/label_text.py bis     # CB speeches  -> data/labels/bis_labels.csv.gz

The models only CLASSIFY the content of a text. They never see prices or predict returns. The
look-ahead concern (a model that has read post-event news) is handled by (i) the models being small
NLI / finance-sentiment classifiers, (ii) comparing against a no-LLM dictionary baseline, and
(iii) walk-forward evaluation (see src/backtest.py).
"""
import gzip, json, re, sys
import numpy as np, pandas as pd
from config import *


def clean(t: str) -> str:
    t = re.sub(r"https?://\S+", " ", t or "")
    return re.sub(r"\s+", " ", t).strip()


def dict_score(text, pos, neg):
    t = " " + text.lower() + " "
    return sum(t.count(w) for w in pos) - sum(t.count(w) for w in neg)


def zero_shot(texts, labels: dict, bs=16):
    from transformers import pipeline
    zs = pipeline("zero-shot-classification", model=ZS_MODEL, device=-1)
    keys, hyps = list(labels), list(labels.values())
    out = []
    for i in range(0, len(texts), bs):
        r = zs(texts[i:i + bs], candidate_labels=hyps, hypothesis_template="This text {}.", multi_label=False, batch_size=bs)
        r = [r] if isinstance(r, dict) else r
        for x in r:
            m = dict(zip(x["labels"], x["scores"]))
            out.append([m[h] for h in hyps])
        if (i // bs) % 25 == 0: print(f"  zs {i}/{len(texts)}", flush=True)
    return pd.DataFrame(out, columns=keys)


def finbert(texts, bs=32):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained(FINBERT); m = AutoModelForSequenceClassification.from_pretrained(FINBERT).eval()
    id2 = {int(k): v.lower() for k, v in m.config.id2label.items()}
    rows = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], truncation=True, max_length=128, padding=True, return_tensors="pt")
            p = torch.softmax(m(**enc).logits, -1).numpy()
            rows += [{id2[j]: float(r[j]) for j in range(len(id2))} for r in p]
            if (i // bs) % 40 == 0: print(f"  finbert {i}/{len(texts)}", flush=True)
    d = pd.DataFrame(rows)
    return pd.DataFrame({"fb_pos": d["positive"], "fb_neg": d["negative"], "fb_neu": d["neutral"]})


def truth():
    d = pd.DataFrame(json.load(gzip.open(RAW / "truth_archive.json.gz")))
    d["ts"] = pd.to_datetime(d["created_at"], utc=True)
    d = d[d.ts >= TRUTH_START].copy()
    d["text"] = d["content"].map(clean)
    d = d[~d["content"].fillna("").str.startswith("RT")]          # drop plain reposts
    d = d[d.text.str.len() >= 40].drop_duplicates("text").sort_values("ts").reset_index(drop=True)
    print("posts to label:", len(d))
    d["dict_esc"] = [dict_score(t, ESC_WORDS, DEESC_WORDS) for t in d.text]
    for k, w in TOPICS.items(): d["tp_" + k] = [int(any(x in " " + t.lower() + " " for x in w)) for t in d.text]
    # Only market-relevant posts (>=1 topic tag) are scored by the models; the rest get neutral values (CPU budget).
    rel = d[[c for c in d if c.startswith("tp_")]].sum(axis=1) > 0
    print("market-relevant posts:", int(rel.sum()))
    z = pd.DataFrame({k: 0.0 for k in POST_LABELS}, index=d.index); z["other"] = 1.0
    f = pd.DataFrame({"fb_pos": 0.0, "fb_neg": 0.0, "fb_neu": 1.0}, index=d.index)
    z.loc[rel] = zero_shot(d.text[rel].str[:300].tolist(), POST_LABELS).values
    f.loc[rel] = finbert(d.text[rel].str[:300].tolist()).values
    out = pd.concat([d[["id", "ts", "text", "dict_esc"] + [c for c in d if c.startswith("tp_")]], z.add_prefix("zs_"), f], axis=1)
    out["zs_esc"] = out.zs_trade_threat + out.zs_mil_threat - out.zs_trade_deal - out.zs_peace
    out.to_csv(LABELS / "truth_labels.csv.gz", index=False); print("saved", out.shape)


def bis():
    import zipfile
    fr = []
    for y in range(2018, 2027):
        z = zipfile.ZipFile(RAW / f"bis_{y}.zip"); fr.append(pd.read_csv(z.open(f"speeches_{y}.csv")))
    d = pd.concat(fr, ignore_index=True)
    # NOTE: the CSV 'date' column is unreliable (verified against URLs) -> parse date from the URL (rYYMMDD)
    d["pub"] = pd.to_datetime(d.url.str.extract(r"/r(\d{6})")[0], format="%y%m%d", errors="coerce")
    d = d.dropna(subset=["pub", "text"]).copy()
    desc = (d.description.fillna("") + " " + d.title.fillna("")).str.lower()
    d["cb"] = None
    for name, key in CB_KEYS.items():
        d.loc[desc.str.contains(key.lower()) & d.cb.isna(), "cb"] = name
    d = d.dropna(subset=["cb"]).drop_duplicates("url").sort_values("pub").reset_index(drop=True)
    print("G10 speeches:", len(d), d.cb.value_counts().to_dict())
    # 2 chunks (at 25% and 60% of the speech, ~600 chars each) per speech - CPU budget
    chunks, owner = [], []
    for i, t in enumerate(d.text):
        t = clean(t); n = len(t)
        for frac in (0.25, 0.6):
            s = int(max(n - 600, 0) * frac); chunks.append(t[s:s + 600]); owner.append(i)
    z = zero_shot(chunks, CB_LABELS, bs=16); z["i"] = owner
    g = z.groupby("i").mean()
    d["zs_hawk"], d["zs_dove"] = g.hawk.values, g.dove.values
    d["zs_tone"] = d.zs_hawk - d.zs_dove
    d["dict_tone"] = [dict_score(clean(t), HAWK_WORDS, DOVE_WORDS) / max(len(t.split()), 1) * 1000 for t in d.text]
    d[["url", "pub", "cb", "author", "zs_hawk", "zs_dove", "zs_tone", "dict_tone"]].to_csv(LABELS / "bis_labels.csv.gz", index=False)
    print("saved", len(d))


if __name__ == "__main__":
    {"truth": truth, "bis": bis}[sys.argv[1]]()
