"""Exploration (not used in the app): a booking model trained on the calendar.

Finding: its predictions correlate only weakly (r = 0.21) with how often listings were really
booked, because "unavailable" in the calendar often means the host blocked the date.
That is why the final booking model (train_booking.py) uses realized occupancy instead.


Target: is a night unavailable (= booked) in the calendar? We only use the first 90 nights
after the snapshot, because further ahead "unavailable" increasingly means the host blocked
the date rather than a real booking.
Time-based split: train on the first 60 nights, validate on the next 15, test on the last 15.
Same four approaches as the price model, scored with AUC.
"""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
RAW, WORK, MODELS = ROOT / "raw", ROOT / "work", ROOT / "models"
SEED = 42
FILES = {"Antwerp": "antwerp", "Ghent": "ghent", "Brussels": "brussels"}

lst = pd.read_parquet(WORK / "listings_clean.parquet")
amen = [c for c in lst.columns if c.startswith("am_")]
CAT = ["city", "neighborhood", "property_group"]
NUM = ["price", "km_to_center", "accommodates", "bedrooms", "beds", "bathrooms_n", "min_nights", "review_scores_rating"] + amen
DATE = ["weekday", "weekend"]
FEATS = CAT + NUM + DATE

rows = []
for city, f in FILES.items():
    cal = pd.read_csv(RAW / f"{f}_calendar.csv.gz", usecols=["listing_id", "date", "available"], parse_dates=["date"])
    start = cal["date"].min()
    cal = cal[cal["date"] < start + pd.Timedelta(days=90)].copy()
    cal["night"] = (cal["date"] - start).dt.days
    rows.append(cal)
cal = pd.concat(rows)
cal = cal.merge(lst, left_on="listing_id", right_on="id", how="inner")
cal["booked"] = (cal["available"] == "f").astype(int)
cal["weekday"] = cal["date"].dt.dayofweek
cal["weekend"] = cal["weekday"].isin([4, 5]).astype(int)  # Friday and Saturday nights
for c in CAT:
    cal[c] = pd.Categorical(cal[c], categories=sorted(lst[c].unique()))
print("rows", len(cal), "booked share", round(cal.booked.mean(), 3))

tr, va, te = cal[cal.night < 60], cal[(cal.night >= 60) & (cal.night < 75)], cal[cal.night >= 75]
results = {}


def score(name, p_va, p_te, extra=None):
    results[name] = {"val_auc": float(roc_auc_score(va.booked, p_va)), "test_auc": float(roc_auc_score(te.booked, p_te)),
                     "test_brier": float(brier_score_loss(te.booked, p_te)), **(extra or {})}
    print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in results[name].items()})


base = tr.booked.mean()
score("Overall booking rate", np.full(len(va), base), np.full(len(te), base))

pre_lin = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
                             ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM + DATE)])
logit = make_pipeline(pre_lin, LogisticRegression(C=1.0, max_iter=2000)).fit(tr[FEATS], tr.booked)
score("Logistic regression", logit.predict_proba(va[FEATS])[:, 1], logit.predict_proba(te[FEATS])[:, 1])

pre_rf = ColumnTransformer([("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT),
                            ("num", SimpleImputer(strategy="median"), NUM + DATE)])
rf = make_pipeline(pre_rf, RandomForestClassifier(n_estimators=200, min_samples_leaf=50, max_features=0.33, max_samples=0.3,
                                                  n_jobs=-1, random_state=SEED)).fit(tr[FEATS], tr.booked)
score("Random forest", rf.predict_proba(va[FEATS])[:, 1], rf.predict_proba(te[FEATS])[:, 1])

params = dict(objective="binary", learning_rate=0.1, num_leaves=31, min_child_samples=200, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, verbose=-1, seed=SEED)
ev = {}
gbm = lgb.train(params, lgb.Dataset(tr[FEATS], tr.booked), num_boost_round=4000,
                valid_sets=[lgb.Dataset(tr[FEATS], tr.booked), lgb.Dataset(va[FEATS], va.booked)], valid_names=["train", "val"],
                callbacks=[lgb.early_stopping(100, verbose=False), lgb.record_evaluation(ev)])
bi = gbm.best_iteration
p_te = gbm.predict(te[FEATS], num_iteration=bi)
score("LightGBM", gbm.predict(va[FEATS], num_iteration=bi), p_te, {"best_iteration": int(bi)})
winner = max(results, key=lambda k: results[k]["val_auc"])
print("winner on validation:", winner)

# calibration: predicted vs observed booking rate, in 10 bins (test set)
bins = pd.qcut(p_te, 10, duplicates="drop")
calib = pd.DataFrame({"p": p_te, "y": te.booked.values}).groupby(bins, observed=True).mean()
gbm.save_model(str(ROOT / "work" / "calendar_booking_lgbm.txt"), num_iteration=bi)

# Level calibration. The calendar mixes real bookings with nights the host blocked, so the raw
# probabilities are too high. We map each listing's average predicted probability onto its realized
# occupancy over the past year (Inside Airbnb's review-based estimate) with isotonic regression.
from sklearn.isotonic import IsotonicRegression
cal["p"] = gbm.predict(cal[FEATS], num_iteration=bi)
per = cal.groupby("listing_id").agg(p=("p", "mean"), occ=("estimated_occupancy_l365d", "first"))
per["occ"] = (per["occ"] / 365).clip(0, 1)
iso = IsotonicRegression(y_min=0.02, y_max=0.95, out_of_bounds="clip").fit(per["p"], per["occ"])
grid = np.linspace(0, 1, 101)
iso_map = {"x": grid.round(2).tolist(), "y": np.round(iso.predict(grid), 4).tolist()}
print("calibrated mean occupancy", round(float(iso.predict(per["p"]).mean()), 3), "realized", round(float(per["occ"].mean()), 3),
      "corr", round(float(np.corrcoef(iso.predict(per["p"]), per["occ"])[0, 1]), 3))
json.dump({"results": results, "winner": winner, "features": FEATS,
           "split": {"train_nights": 60, "val_nights": 15, "test_nights": 15, "rows": int(len(cal)),
                     "train_rows": int(len(tr)), "val_rows": int(len(va)), "test_rows": int(len(te)),
                     "start": str(cal["date"].min().date()), "end": str(cal["date"].max().date())},
           "calibration": {"pred": calib.p.round(3).tolist(), "obs": calib.y.round(3).tolist()},
           "curve": {"train": [round(x, 4) for x in ev["train"]["binary_logloss"]], "val": [round(x, 4) for x in ev["val"]["binary_logloss"]],
                     "best_iteration": int(bi)},
           "train_month_share": {int(k): float(v) for k, v in tr.date.dt.month.value_counts(normalize=True).items()},
           "booked_share": float(cal.booked.mean()), "iso": iso_map},
          open(ROOT / "work" / "calendar_booking_meta.json", "w"))
print(calib.round(3))
