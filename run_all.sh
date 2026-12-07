#!/usr/bin/env bash
# Regenerates every table and figure. Steps 1-2 are skipped automatically if cached files exist.
set -e
pip install -r requirements.txt
python src/download_data.py                 # raw data (Yahoo's 730d/60d intraday windows ROLL: raw FX files are committed for exact reproduction)
[ -f data/labels/truth_labels.csv.gz ] || python src/label_text.py truth    # ~15 min on 2 CPU cores
[ -f data/labels/bis_labels.csv.gz ]   || python src/label_text.py bis      # ~30 min on 2 CPU cores
python src/layer1_events.py                 # hourly event study + walk-forward backtest (~2 min)
python src/layer1b_highfreq.py              # 5-minute check, last 60 days
python src/layer1c_hourly_regressions.py    # hourly regressions + FDR adjustment
python src/layer2_centralbank.py            # monthly G10 central-bank-tone portfolio
python src/diagnostics.py 80                 # timestamp checks + planted-effect simulation (~15 min)
python src/layer3_volatility.py
python src/layer4_surprise.py
python src/layer4b_robustness.py
python src/export_dashboard_data.py        # small CSVs for the dashboard
python src/build_dashboard.py              # dashboard/index.html (plain-English results page)
