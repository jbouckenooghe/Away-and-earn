"""Step 7: how precise is the estimate? (bootstrap)

We retrain both models 15 times, each time on a resampled version of the training data
(drawn with replacement). The spread of their predictions shows how much the estimate for
a typical apartment would change with slightly different data: the app shows the middle 80%.

This measures the precision of the estimate, not the spread between individual hosts,
which is much larger (see the "How sure are we?" section of the app).
"""
import json
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work"
MODELS = ROOT / "app" / "models" if (ROOT / "app").exists() else ROOT / "models"
BOOT = MODELS / "bootstrap"
BOOT.mkdir(exist_ok=True)
N, SEED = 15, 42

df = pd.read_parquet(WORK / "listings_clean.parquet")
for c in ["city", "neighborhood", "property_group"]:
    df[c] = df[c].astype("category")
df["occ"] = (df["estimated_occupancy_l365d"] / 365).clip(0, 1)
train, rest = train_test_split(df, test_size=0.30, random_state=SEED, stratify=df["city"])
val, test = train_test_split(rest, test_size=0.50, random_state=SEED, stratify=rest["city"])
pf = json.load(open(MODELS / "price_meta.json"))["features"]
bf = json.load(open(MODELS / "booking_meta.json"))["features"]

rng = np.random.default_rng(SEED)
spread = []
for i in range(N):
    s = train.iloc[rng.integers(0, len(train), len(train))]
    pm = lgb.train(dict(objective="l1", learning_rate=0.08, num_leaves=31, min_child_samples=10, subsample=0.8, subsample_freq=1,
                        colsample_bytree=0.8, verbose=-1, seed=i), lgb.Dataset(s[pf], s["price"]), num_boost_round=250)
    a, b = s.copy(), s.copy()
    a["y"], a["w"], b["y"], b["w"] = 1, s["occ"] * 365, 0, (1 - s["occ"]) * 365
    e = pd.concat([a, b])
    bm = lgb.train(dict(objective="binary", learning_rate=0.06, num_leaves=31, min_child_samples=20, subsample=0.8, subsample_freq=1,
                        colsample_bytree=0.8, verbose=-1, seed=i), lgb.Dataset(e[bf], e["y"], weight=e["w"]), num_boost_round=150)
    pm.save_model(str(BOOT / f"price_{i}.txt"))
    bm.save_model(str(BOOT / f"booking_{i}.txt"))
    X = test.copy()
    X["price"] = pm.predict(test[pf])
    spread.append(X["price"].values * bm.predict(X[bf]))
spread = np.array(spread)
rel = (np.quantile(spread, 0.9, axis=0) - np.quantile(spread, 0.1, axis=0)) / np.median(spread, axis=0)
print("typical width of the 80% band on test apartments:", np.round(np.quantile(rel, [0.25, 0.5, 0.75]), 3))
json.dump({"n": N, "median_relative_width": float(np.median(rel))}, open(BOOT / "info.json", "w"))

# For comparison: the spread between individual hosts. Real earnings (asking price x estimated occupancy)
# of test apartments divided by what the main models predicted for them.
P = lgb.Booster(model_file=str(MODELS / "price_lgbm.txt"))
B = lgb.Booster(model_file=str(MODELS / "booking_lgbm.txt"))
X = test.copy()
X["price"] = P.predict(test[pf])
ratio = (test["price"] * test["occ"]) / (X["price"] * B.predict(X[bf]))
occ_city = df.groupby("city", observed=True)["occ"].mean().round(3).to_dict()
json.dump({"n": N, "median_relative_width": float(np.median(rel)),
           "host_spread_80": [round(float(ratio.quantile(0.1)), 2), round(float(ratio.quantile(0.9)), 2)],
           "host_spread_50": [round(float(ratio.quantile(0.25)), 2), round(float(ratio.quantile(0.75)), 2)],
           "mean_occupancy": occ_city}, open(BOOT / "info.json", "w"), indent=1)
print(open(BOOT / "info.json").read())
