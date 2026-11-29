"""Step 9: 5-fold cross-validation.

One train/validation split can be lucky or unlucky. Here the 85% of listings that are not in the
test set are split into 5 folds; every model is trained 5 times, each time scored on the fold it
did not see. We report the mean and the spread. The test set stays untouched.
Settings are the ones chosen earlier on the validation set.
"""
import json
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work"
MODELS = ROOT / "app" / "models" if (ROOT / "app").exists() else ROOT / "models"
SEED = 42
pm, bm = json.load(open(MODELS / "price_meta.json")), json.load(open(MODELS / "booking_meta.json"))
df = pd.read_parquet(WORK / "listings_clean.parquet")
CAT = ["city", "neighborhood", "property_group"]
for c in CAT:
    df[c] = df[c].astype("category")
df["occ"] = (df["estimated_occupancy_l365d"] / 365).clip(0, 1)
train, rest = train_test_split(df, test_size=0.30, random_state=SEED, stratify=df["city"])
val, test = train_test_split(rest, test_size=0.50, random_state=SEED, stratify=rest["city"])
dev = pd.concat([train, val])  # everything except the test set

PF, BF = pm["features"], bm["features"]
PNUM, BNUM = [f for f in PF if f not in CAT], [f for f in BF if f not in CAT]
r_p, r_b = pm["results"], bm["results"]


def lin_pre(num):
    return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
                              ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num)])


def rf_pre(num):
    return ColumnTransformer([("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT),
                              ("num", SimpleImputer(strategy="median"), num)])


def expand(d):
    a, b = d.copy(), d.copy()
    a["y"], a["w"], b["y"], b["w"] = 1, d["occ"] * 365, 0, (1 - d["occ"]) * 365
    return pd.concat([a, b], ignore_index=True)


def auc(model_p, d):
    p = np.concatenate([model_p, model_p])
    y = np.r_[np.ones(len(d)), np.zeros(len(d))]
    w = np.r_[d["occ"], 1 - d["occ"]]
    return roc_auc_score(y, p, sample_weight=w)


price = {k: [] for k in r_p}
book = {k: [] for k in r_b}
for fold, (i_tr, i_va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(dev, dev["city"])):
    tr, va = dev.iloc[i_tr], dev.iloc[i_va]
    # price
    med_n = tr.groupby(["city", "neighborhood"], observed=True)["price"].median()
    med_c = tr.groupby("city", observed=True)["price"].median()
    base = np.array([med_n.get((c, n), med_c[c]) for c, n in zip(va["city"], va["neighborhood"])])
    price["Neighborhood median"].append(mean_absolute_error(va.price, base))
    lin = make_pipeline(lin_pre(PNUM), Ridge(alpha=r_p["Linear regression"]["alpha"])).fit(tr[PF], np.log(tr.price))
    price["Linear regression"].append(mean_absolute_error(va.price, np.exp(lin.predict(va[PF]))))
    rf = make_pipeline(rf_pre(PNUM), RandomForestRegressor(n_estimators=400, min_samples_leaf=r_p["Random forest"]["min_samples_leaf"],
                                                           max_features=r_p["Random forest"]["max_features"], n_jobs=-1, random_state=SEED)).fit(tr[PF], tr.price)
    price["Random forest"].append(mean_absolute_error(va.price, rf.predict(va[PF])))
    g = lgb.train(dict(objective="l1", learning_rate=0.03, num_leaves=r_p["LightGBM"]["num_leaves"], min_child_samples=r_p["LightGBM"]["min_child_samples"],
                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, seed=SEED),
                  lgb.Dataset(tr[PF], tr.price), num_boost_round=r_p["LightGBM"]["best_iteration"])
    price["LightGBM"].append(mean_absolute_error(va.price, g.predict(va[PF])))
    # booking
    etr = expand(tr)
    book["Overall booking rate"].append(0.5)
    lo = make_pipeline(lin_pre(BNUM), LogisticRegression(C=r_b["Logistic regression"]["C"], max_iter=3000)).fit(etr[BF], etr.y, logisticregression__sample_weight=etr.w)
    book["Logistic regression"].append(auc(lo.predict_proba(va[BF])[:, 1], va))
    rfc = make_pipeline(rf_pre(BNUM), RandomForestClassifier(n_estimators=400, min_samples_leaf=r_b["Random forest"]["min_samples_leaf"], max_features=0.33,
                                                             n_jobs=-1, random_state=SEED)).fit(etr[BF], etr.y, randomforestclassifier__sample_weight=etr.w)
    book["Random forest"].append(auc(rfc.predict_proba(va[BF])[:, 1], va))
    gb = lgb.train(dict(objective="binary", learning_rate=0.02, num_leaves=r_b["LightGBM"]["num_leaves"], min_child_samples=20, subsample=0.8, subsample_freq=1,
                        colsample_bytree=0.8, verbose=-1, seed=SEED), lgb.Dataset(etr[BF], etr.y, weight=etr.w), num_boost_round=r_b["LightGBM"]["best_iteration"])
    book["LightGBM"].append(auc(gb.predict(va[BF]), va))
    print("fold", fold + 1, {k: round(v[-1], 2) for k, v in price.items()}, {k: round(v[-1], 3) for k, v in book.items()})

out = {"folds": 5, "rows": int(len(dev)),
       "price": {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "folds": [round(x, 2) for x in v]} for k, v in price.items()},
       "booking": {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "folds": [round(x, 4) for x in v]} for k, v in book.items()}}
out["price_winner"] = min(out["price"], key=lambda k: out["price"][k]["mean"])
out["booking_winner"] = max(out["booking"], key=lambda k: out["booking"][k]["mean"])
json.dump(out, open(MODELS / "cv.json", "w"), indent=1)
for part in ["price", "booking"]:
    print(part, {k: f"{v['mean']:.3f} ± {v['std']:.3f}" for k, v in out[part].items()}, "winner:", out[f"{part}_winner"])
