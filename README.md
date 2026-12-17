# Crash Severity Risk Index
Random Forest that estimates how likely a road crash is to be **serious or fatal** (UK STATS19 data), with a static website.

## Run
1. `python -m venv .venv` then activate it, then `pip install -r requirements.txt`
2. Demo (synthetic, pipeline test only): `python train_real.py --demo`
3. Real data (download "Road Safety Data" from Kaggle): `python train_real.py --acc Accident_Information.csv --veh Vehicle_Information.csv`
4. Open `docs/index.html` (double-click) or serve with VS Code Live Server. The banner shows whether the model is DEMO or real.

## Publish
GitHub repo > Settings > Pages > Deploy from branch `main`, folder `/docs`.

## Honest limits
Estimates severity given a crash, not crash probability. UK-trained, not validated for India. Educational prototype.
