"""Crash-severity risk index trained on UK STATS19 (Kaggle "Road Safety Data").
  python train_real.py --demo                                   # SYNTHETIC data, pipeline test only
  python train_real.py --acc Accident_Information.csv --veh Vehicle_Information.csv   # real data
Writes docs/model.js (read by the website) and metrics.json."""
import argparse, json, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

CATS = {"light": ["day", "dark_lit", "dark_unlit"], "weather": ["fine", "rain", "snow", "fog", "wind"],
        "surface": ["dry", "wet", "snow_ice"], "urban": ["urban", "rural"], "vehicle": ["two_wheeler", "car", "bus_truck", "other"]}
FEATURES = ["speed_limit", "age", "hour", "light", "weather", "surface", "urban", "vehicle"]
ACC_COLS = {"accident_index", "accident_severity", "speed_limit", "time", "light_conditions", "weather_conditions",
            "road_surface_conditions", "urban_or_rural_area", "police_force"}
VEH_COLS = {"accident_index", "vehicle_type", "age_of_driver", "age_band_of_driver"}

def norm(s, rules, codes):
    """Map a column to our categories. Works for numeric DfT codes and for Kaggle text labels."""
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().mean() > 0.8: return num.map(codes)
    t, out = s.astype(str).str.lower(), pd.Series(np.nan, index=s.index, dtype=object)
    for key, val in rules: out[t.str.contains(key, regex=False) & out.isna()] = val
    return out

def ages(v):
    if "age_of_driver" in v: a = pd.to_numeric(v["age_of_driver"], errors="coerce"); return a.where(a > 0)
    n = v["age_band_of_driver"].astype(str).str.findall(r"\d+")
    return n.map(lambda x: np.mean([float(i) for i in x]) if x else np.nan)

def build(acc, veh):
    acc.columns = [c.strip().lower() for c in acc.columns]; veh.columns = [c.strip().lower() for c in veh.columns]
    sev = acc["accident_severity"]; sn = pd.to_numeric(sev, errors="coerce")
    y = sn.isin([1, 2]) if sn.notna().mean() > .8 else sev.astype(str).str.lower().str.contains("fatal|serious")
    d = pd.DataFrame({"idx": acc["accident_index"], "y": y.astype(int), "speed_limit": pd.to_numeric(acc["speed_limit"], errors="coerce"),
        "hour": pd.to_numeric(acc["time"].astype(str).str[:2], errors="coerce"),
        "light": norm(acc["light_conditions"], [("daylight", "day"), ("lights unlit", "dark_unlit"), ("no lighting", "dark_unlit"), ("lights lit", "dark_lit")], {1: "day", 4: "dark_lit", 5: "dark_unlit", 6: "dark_unlit"}),
        "weather": norm(acc["weather_conditions"], [("fog", "fog"), ("snow", "snow"), ("high wind", "wind"), ("rain", "rain"), ("fine", "fine")], {1: "fine", 2: "rain", 3: "snow", 4: "wind", 5: "rain", 6: "snow", 7: "fog"}),
        "surface": norm(acc["road_surface_conditions"], [("snow", "snow_ice"), ("ice", "snow_ice"), ("frost", "snow_ice"), ("flood", "wet"), ("wet", "wet"), ("dry", "dry")], {1: "dry", 2: "wet", 3: "snow_ice", 4: "snow_ice", 5: "wet"}),
        "urban": norm(acc["urban_or_rural_area"], [("urban", "urban"), ("rural", "rural")], {1: "urban", 2: "rural"}),
        "group": acc["police_force"] if "police_force" in acc else np.nan})
    v = veh.drop_duplicates("accident_index")   # first vehicle of each crash
    codes = {**{k: "two_wheeler" for k in (2, 3, 4, 5, 23, 97)}, 8: "car", 9: "car", **{k: "bus_truck" for k in (10, 11, 19, 20, 21, 98)}}
    rules = [("motorcycle", "two_wheeler"), ("moped", "two_wheeler"), ("taxi", "car"), ("car", "car"), ("bus", "bus_truck"), ("coach", "bus_truck"), ("goods", "bus_truck"), ("van", "bus_truck")]
    v = pd.DataFrame({"idx": v["accident_index"], "age": ages(v), "vehicle": norm(v["vehicle_type"], rules, codes).fillna("other")})
    d = d.merge(v, on="idx").dropna(subset=[c for c in FEATURES if c != "vehicle"] + ["vehicle"])
    d = d[d.age.between(16, 95) & d.speed_limit.between(10, 80)].copy()
    for c, vals in CATS.items(): d[c] = d[c].map({x: i for i, x in enumerate(vals)})
    return d.dropna(subset=FEATURES).reset_index(drop=True)

def demo(n=60000, seed=7):
    r = np.random.default_rng(seed)
    acc = pd.DataFrame({"accident_index": np.arange(n), "speed_limit": r.choice([20, 30, 40, 50, 60, 70], n, p=[.05, .45, .1, .1, .2, .1]),
        "time": [f"{h:02d}:00" for h in r.integers(0, 24, n)], "light_conditions": r.choice([1, 4, 5, 6], n, p=[.72, .2, .03, .05]),
        "weather_conditions": r.choice([1, 2, 3, 4, 5, 7], n, p=[.78, .13, .01, .03, .03, .02]), "road_surface_conditions": r.choice([1, 2, 3, 4], n, p=[.7, .26, .01, .03]),
        "urban_or_rural_area": r.choice([1, 2], n, p=[.6, .4]), "police_force": r.integers(1, 40, n)})
    veh = pd.DataFrame({"accident_index": acc.accident_index, "vehicle_type": r.choice([9, 9, 9, 3, 5, 11, 20, 90], n), "age_of_driver": r.integers(17, 85, n)})
    z = (acc.speed_limit - 30) / 25 + (acc.light_conditions > 1) * .5 + acc.weather_conditions.isin([3, 7]) * .4 + veh.vehicle_type.isin([3, 5]) * .9 + (veh.age_of_driver < 24) * .3 + (acc.urban_or_rural_area == 2) * .5 - 1.8
    acc["accident_severity"] = np.where(r.random(n) < 1 / (1 + np.exp(-z)), 2, 3)
    return acc, veh

def evaluate(m, X, y):
    p = m.predict_proba(X)[:, 1]
    return {"roc_auc": round(roc_auc_score(y, p), 4), "pr_auc": round(average_precision_score(y, p), 4), "brier": round(brier_score_loss(y, p), 4)}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--demo", action="store_true"); ap.add_argument("--acc"); ap.add_argument("--veh"); a = ap.parse_args()
    if a.demo: acc, veh = demo()
    elif a.acc and a.veh:
        acc = pd.read_csv(a.acc, low_memory=False, usecols=lambda c: c.strip().lower() in ACC_COLS)
        veh = pd.read_csv(a.veh, low_memory=False, usecols=lambda c: c.strip().lower() in VEH_COLS)
    else: ap.error("use --demo, or give --acc and --veh")
    d = build(acc, veh); X, y = d[FEATURES], d["y"]
    if d["group"].notna().all(): tr, te = next(GroupShuffleSplit(1, test_size=.2, random_state=42).split(d, groups=d["group"])); split = "held-out police forces"
    else: tr, te = train_test_split(np.arange(len(d)), test_size=.2, random_state=42, stratify=y); split = "random 80/20"
    Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
    rf = RandomForestClassifier(n_estimators=60, max_depth=10, min_samples_leaf=max(20, len(Xtr) // 1000), random_state=42, n_jobs=-1).fit(Xtr, ytr)
    hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=.08, categorical_features=[3, 4, 5, 6, 7], random_state=42).fit(Xtr, ytr)
    s = rf.predict_proba(Xte)[:, 1]; q60, q90 = np.quantile(s, [.6, .9]); band = np.where(s >= q90, "RED", np.where(s >= q60, "AMBER", "GREEN"))
    rates = {b: round(float(yte[band == b].mean()), 4) for b in ("GREEN", "AMBER", "RED")}
    base = float(yte.mean()); meta = {"real": not a.demo, "source": "SYNTHETIC demo data (pipeline test only)" if a.demo else "UK STATS19 (real crash records)",
        "n_train": len(Xtr), "n_test": len(Xte), "split": split, "base_rate": round(base, 4), "q60": float(q60), "q90": float(q90), "bands": rates,
        "rf": evaluate(rf, Xte, yte), "hgb": evaluate(hgb, Xte, yte), "majority_accuracy": round(1 - base, 4)}
    trees = [{"f": t.tree_.feature.tolist(), "t": [round(float(v), 3) for v in t.tree_.threshold], "l": t.tree_.children_left.tolist(),
              "r": t.tree_.children_right.tolist(), "p": [round(float(v[0][1] / v[0].sum()), 4) for v in t.tree_.value]} for t in rf.estimators_]
    model = {"features": FEATURES, "cats": CATS, "meta": meta, "trees": trees}
    open("docs/model.js", "w").write("window.RISK_MODEL=" + json.dumps(model, separators=(",", ":")) + ";")
    json.dump(meta, open("metrics.json", "w"), indent=1)
    print(json.dumps(meta, indent=1)); print("\nAlways guessing 'not severe' scores", meta["majority_accuracy"], "accuracy, so judge by ROC-AUC / PR-AUC (0.5 / base rate = random).")
if __name__ == "__main__": main()
