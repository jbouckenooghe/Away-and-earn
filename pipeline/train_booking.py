"""Step 4: the booking model (classification).

Question: what is the chance that a night of this apartment gets booked?
Label: Inside Airbnb's estimate of how many nights each listing was really occupied in the
past year (based on reviews). Every listing contributes its booked nights (label 1) and its
free nights (label 0), via sample weights, so a classifier learns P(booked night).

(A first attempt used the calendar's "unavailable" flag as the label; see
explore_calendar_booking.py for why that was dropped.)

Same listing-level 70/15/15 split as the price model, same four approaches, scored with AUC.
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
from sklearn.metrics import roc_auc_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
WORK, MODELS = ROOT / "work", ROOT / "models"
SEED = 42

df = pd.read_parquet(WORK / "listings_clean.parquet")
amen = [c for c in df.columns if c.startswith("am_")]
CAT = ["city", "neighborhood", "property_group"]
NUM = ["price", "latitude", "longitude", "km_to_center", "accommodates", "bedrooms", "beds", "bathrooms_n", "min_nights", "review_scores_rating"] + amen
FEATS = CAT + NUM
for c in CAT:
    df[c] = df[c].astype("category")
df["occ"] = (df["estimated_occupancy_l365d"] / 365).clip(0, 1)

# identical split to the price model (same data, same seed)
train, rest = train_test_split(df, test_size=0.30, random_state=SEED, stratify=df["city"])
val, test = train_test_split(rest, test_size=0.50, random_state=SEED, stratify=rest["city"])


def expand(d):
    """Each listing becomes two weighted rows: booked nights (y=1) and free nights (y=0)."""
    a, b = d.copy(), d.copy()
    a["y"], a["w"] = 1, d["occ"] * 365
    b["y"], b["w"] = 0, (1 - d["occ"]) * 365
    return pd.concat([a, b], ignore_index=True)


tr, va, te = expand(train), expand(val), expand(test)
results = {}


def score(name, p_va, p_te, extra=None):
    # p_* are per-listing probabilities; AUC is computed over all nights (weighted rows)
    pv, pt = np.concatenate([p_va, p_va]), np.concatenate([p_te, p_te])
    results[name] = {"val_auc": float(roc_auc_score(va.y, pv, sample_weight=va.w)),
                     "test_auc": float(roc_auc_score(te.y, pt, sample_weight=te.w)),
                     "val_mae_pp": float(mean_absolute_error(val.occ, p_va) * 100),
                     "test_mae_pp": float(mean_absolute_error(test.occ, p_te) * 100), **(extra or {})}
    print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in results[name].items()})


base = np.average(tr.y, weights=tr.w)
score("Overall booking rate", np.full(len(val), base), np.full(len(test), base))

pre_lin = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
                             ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM)])
best = None
for C in [0.1, 1.0, 10.0]:
    m = make_pipeline(pre_lin, LogisticRegression(C=C, max_iter=3000)).fit(tr[FEATS], tr.y, logisticregression__sample_weight=tr.w)
    auc = roc_auc_score(va.y, np.concatenate([m.predict_proba(val[FEATS])[:, 1]] * 2), sample_weight=va.w)
    if best is None or auc > best[0]:
        best = (auc, C, m)
logit = best[2]
score("Logistic regression", logit.predict_proba(val[FEATS])[:, 1], logit.predict_proba(test[FEATS])[:, 1], {"C": best[1]})

pre_rf = ColumnTransformer([("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT),
                            ("num", SimpleImputer(strategy="median"), NUM)])
best = None
for leaf in [20, 50]:
    m = make_pipeline(pre_rf, RandomForestClassifier(n_estimators=400, min_samples_leaf=leaf, max_features=0.33, n_jobs=-1,
                                                     random_state=SEED)).fit(tr[FEATS], tr.y, randomforestclassifier__sample_weight=tr.w)
    auc = roc_auc_score(va.y, np.concatenate([m.predict_proba(val[FEATS])[:, 1]] * 2), sample_weight=va.w)
    if best is None or auc > best[0]:
        best = (auc, leaf, m)
rf = best[2]
score("Random forest", rf.predict_proba(val[FEATS])[:, 1], rf.predict_proba(test[FEATS])[:, 1], {"min_samples_leaf": best[1]})

best = None
for leaves in [7, 15, 31]:
    params = dict(objective="binary", learning_rate=0.02, num_leaves=leaves, min_child_samples=20, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, verbose=-1, seed=SEED)
    ev = {}
    m = lgb.train(params, lgb.Dataset(tr[FEATS], tr.y, weight=tr.w), num_boost_round=3000,
                  valid_sets=[lgb.Dataset(tr[FEATS], tr.y, weight=tr.w), lgb.Dataset(va[FEATS], va.y, weight=va.w)],
                  valid_names=["train", "val"], callbacks=[lgb.early_stopping(150, verbose=False), lgb.record_evaluation(ev)])
    auc = roc_auc_score(va.y, np.concatenate([m.predict(val[FEATS], num_iteration=m.best_iteration)] * 2), sample_weight=va.w)
    if best is None or auc > best[0]:
        best = (auc, params, m, ev)
_, params, gbm, ev = best
bi = gbm.best_iteration
score("LightGBM", gbm.predict(val[FEATS], num_iteration=bi), gbm.predict(test[FEATS], num_iteration=bi),
      {"best_iteration": int(bi), "num_leaves": params["num_leaves"]})
winner = max(results, key=lambda k: results[k]["val_auc"])
print("winner on validation:", winner)

p_te = gbm.predict(test[FEATS], num_iteration=bi)
bins = pd.qcut(p_te, 8, duplicates="drop")
calib = pd.DataFrame({"p": p_te, "y": test.occ.values}).groupby(bins, observed=True).mean()
gbm.save_model(str(MODELS / "booking_lgbm.txt"), num_iteration=bi)
cal_meta = json.load(open(WORK / "calendar_booking_meta.json"))
step = max(1, len(ev["val"]["binary_logloss"]) // 120)
json.dump({"results": results, "winner": winner, "features": FEATS,
           "split": {"train": len(train), "val": len(val), "test": len(test)},
           "calibration": {"pred": calib.p.round(3).tolist(), "obs": calib.y.round(3).tolist()},
           "curve": {"iters": list(range(1, len(ev["val"]["binary_logloss"]) + 1, step)),
                     "train": ev["train"]["binary_logloss"][::step], "val": ev["val"]["binary_logloss"][::step], "best_iteration": int(bi)},
           "mean_occupancy": float(df.occ.mean()),
           "calendar_attempt": {"test_auc": cal_meta["results"]["LightGBM"]["test_auc"], "corr_with_real_occupancy": 0.21}},
          open(MODELS / "booking_meta.json", "w"))
print(calib.round(3))
