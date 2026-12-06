"""Step 1: download all raw data (free sources only). Re-runnable; skips files already present.

Sources
- Truth Social posts (UTC timestamps): CNN public archive  https://ix.cnn.io/data/truth-social/truth_archive.json
- Central bank speeches: BIS central bankers' speeches (yearly zips)
- Geopolitical Risk (GPR) daily index: Caldara & Iacoviello, matteoiacoviello.com
- FX (hourly, last ~730 days; daily since 2017) and VIX / DXY: Yahoo Finance via yfinance
"""
import gzip, json, os, shutil, subprocess, sys, time
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

FX = {  # name -> yahoo ticker (quote convention noted in config.py)
    "EURUSD": "EURUSD=X", "GBPUSD": "GBPUSD=X", "USDJPY": "JPY=X", "USDCHF": "CHF=X",
    "USDCAD": "CAD=X", "AUDUSD": "AUDUSD=X", "NZDUSD": "NZDUSD=X", "USDNOK": "NOK=X",
    "USDSEK": "SEK=X", "USDCNH": "CNH=X", "USDMXN": "MXN=X",
}
EXTRA_DAILY = {"DXY": "DX-Y.NYB", "VIX": "^VIX"}


def curl(url: str, out: Path, tries: int = 4):
    if out.exists() and out.stat().st_size > 0:
        print("have", out.name); return
    for i in range(tries):
        r = subprocess.run(["curl", "-sL", "-m", "180", "--fail", "-o", str(out), url])
        if r.returncode == 0:
            print("got", out.name, out.stat().st_size); return
        time.sleep(3 * (i + 1))
    raise RuntimeError(f"failed {url}")


def truth():
    tmp = RAW / "truth_archive.json"
    gz = RAW / "truth_archive.json.gz"
    if gz.exists(): print("have", gz.name); return
    curl("https://ix.cnn.io/data/truth-social/truth_archive.json", tmp)
    with open(tmp, "rb") as f, gzip.open(gz, "wb") as g: shutil.copyfileobj(f, g)
    tmp.unlink()


def bis():
    for y in range(2018, 2027):
        curl(f"https://www.bis.org/pages/download-central-bankers-speeches/speeches-{y}.zip", RAW / f"bis_{y}.zip")


def gpr():
    curl("https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls", RAW / "gpr_daily.xls")


def fx():
    for name, tk in {**FX, **EXTRA_DAILY}.items():
        for kind, kw in (("hourly", dict(period="730d", interval="1h")),
                         ("daily", dict(start="2017-01-01", interval="1d"))):
            if kind == "hourly" and name in EXTRA_DAILY: continue
            out = RAW / f"{name}_{kind}.csv.gz"
            if out.exists(): print("have", out.name); continue
            for i in range(3):
                d = yf.download(tk, progress=False, auto_adjust=False, **kw)
                if len(d): break
                time.sleep(2)
            if isinstance(d.columns, pd.MultiIndex): d.columns = d.columns.get_level_values(0)
            d.index.name = "ts"
            d.to_csv(out); print("fx", out.name, d.shape)


if __name__ == "__main__":
    truth(); bis(); gpr(); fx()
