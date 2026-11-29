"""Step 2: the price model (regression).

Compares four approaches on the same train / validation / test split:
  1. baseline      - median price of the neighborhood (no learning)
  2. linear        - ridge regression on log(price)
  3. random forest - many independent trees, averaged
  4. LightGBM      - gradient boosting with early stopping
The winner is picked on the validation set; the test set is only used once, for the final score.
"""
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.impute import SimpleImputer

ROOT = Path(__file__).resolve().parent.parent
WORK, MODELS = ROOT / "work", ROOT / "models"
MODELS.mkdir(parents=True, exist_ok=True)
SEED = 42

df = pd.read_parquet(WORK / "listings_clean.parquet")
amen = [c for c in df.columns if c.startswith("am_")]
CAT = ["city", "neighborhood", "property_group"]
NUM = ["latitude", "longitude", "km_to_center", "accommodates", "bedrooms", "beds", "bathrooms_n", "min_nights", "review_scores_rating"] + amen
FEATS = CAT + NUM
for c in CAT:
    df[c] = df[c].astype("category")

# 70 / 15 / 15 split. Each listing is one row, so a listing never appears in two parts.
train, rest = train_test_split(df, test_size=0.30, random_state=SEED, stratify=df["city"])
val, test = train_test_split(rest, test_size=0.50, random_state=SEED, stratify=rest["city"])
y_tr, y_va, y_te = train["price"], val["price"], test["price"]
print("rows", len(train), len(val), len(test))

results = {}


def score(name, p_va, p_te, extra=None):
    results[name] = {"val_mae": float(mean_absolute_error(y_va, p_va)), "test_mae": float(mean_absolute_error(y_te, p_te)),
                     "val_r2": float(r2_score(y_va, p_va)), "test_r2": float(r2_score(y_te, p_te)), **(extra or {})}
    print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in results[name].items()})


# 1. baseline: neighborhood median from the training data (city median as fallback)
med_n = train.groupby(["city", "neighborhood"], observed=True)["price"].median()
med_c = train.groupby("city", observed=True)["price"].median()
def baseline(d):
    return np.array([med_n.get((c, n), med_c[c]) for c, n in zip(d["city"], d["neighborhood"])])
score("Neighborhood median", baseline(val), baseline(test))

# 2. linear regression (ridge) on log price, tuned on validation
pre_lin = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM)])
best = None
for alpha in [0.1, 1, 3, 10, 30]:
    m = make_pipeline(pre_lin, Ridge(alpha=alpha)).fit(train[FEATS], np.log(y_tr))
    mae = mean_absolute_error(y_va, np.exp(m.predict(val[FEATS])))
    if best is None or mae < best[0]:
        best = (mae, alpha, m)
lin = best[2]
score("Linear regression", np.exp(lin.predict(val[FEATS])), np.exp(lin.predict(test[FEATS])), {"alpha": best[1]})

# 3. random forest, tuned on validation
pre_rf = ColumnTransformer([
    ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT),
    ("num", SimpleImputer(strategy="median"), NUM)])
best = None
for leaf in [1, 3, 5]:
    for mf in [0.33, 0.5]:
        m = make_pipeline(pre_rf, RandomForestRegressor(n_estimators=400, min_samples_leaf=leaf, max_features=mf,
                                                        n_jobs=-1, random_state=SEED)).fit(train[FEATS], y_tr)
        mae = mean_absolute_error(y_va, m.predict(val[FEATS]))
        if best is None or mae < best[0]:
            best = (mae, (leaf, mf), m)
rf = best[2]
score("Random forest", rf.predict(val[FEATS]), rf.predict(test[FEATS]), {"min_samples_leaf": best[1][0], "max_features": best[1][1]})

# 4. LightGBM with early stopping, tuned on validation
best = None
for leaves in [15, 31]:
    for mcs in [10, 20]:
        params = dict(objective="l1", learning_rate=0.03, num_leaves=leaves, min_child_samples=mcs,
                      subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, seed=SEED)
        ev = {}
        m = lgb.train(params, lgb.Dataset(train[FEATS], y_tr), num_boost_round=3000,
                      valid_sets=[lgb.Dataset(train[FEATS], y_tr), lgb.Dataset(val[FEATS], y_va)], valid_names=["train", "val"],
                      callbacks=[lgb.early_stopping(150, verbose=False), lgb.record_evaluation(ev)])
        mae = mean_absolute_error(y_va, m.predict(val[FEATS], num_iteration=m.best_iteration))
        if best is None or mae < best[0]:
            best = (mae, params, m, ev)
_, params, gbm, ev = best
bi = gbm.best_iteration
score("LightGBM", gbm.predict(val[FEATS], num_iteration=bi), gbm.predict(test[FEATS], num_iteration=bi),
      {"best_iteration": int(bi), "num_leaves": params["num_leaves"], "min_child_samples": params["min_child_samples"]})

winner = min(results, key=lambda k: results[k]["val_mae"])
print("winner on validation:", winner)

# learning curve (real) + how test predictions move toward reality as trees are added
n_rounds = len(ev["val"]["l1"])
step = max(1, n_rounds // 120)
curve = {"iters": list(range(1, n_rounds + 1, step)),
         "train": [round(ev["train"]["l1"][i - 1], 2) for i in range(1, n_rounds + 1, step)],
         "val": [round(ev["val"]["l1"][i - 1], 2) for i in range(1, n_rounds + 1, step)],
         "best_iteration": int(bi)}
sample = test.sample(120, random_state=SEED)
frames = [i for i in [1, 5, 10, 20, 40, 70, 100, 150, 200, 300, 400, 600, 800, 1000, 1300, 1600, 2000] if i <= bi] + [bi]
conv = {"actual": sample["price"].round(0).tolist(), "frames": [
    {"trees": int(k), "pred": np.round(gbm.predict(sample[FEATS], num_iteration=k), 0).tolist(),
     "mae": round(float(mean_absolute_error(y_te, gbm.predict(test[FEATS], num_iteration=k))), 2)} for k in sorted(set(frames))]}

# SHAP: global importance on the test set
expl = shap.TreeExplainer(gbm)
sv = expl.shap_values(test[FEATS])
imp = pd.Series(np.abs(sv).mean(0), index=FEATS).sort_values(ascending=False)
pred_test = gbm.predict(test[FEATS], num_iteration=bi)

gbm.save_model(str(MODELS / "price_lgbm.txt"), num_iteration=bi)
json.dump({"results": results, "winner": winner, "features": FEATS, "cat": CAT,
           "categories": {c: list(df[c].cat.categories) for c in CAT},
           "split": {"train": len(train), "val": len(val), "test": len(test)},
           "curve": curve, "convergence": conv,
           "importance": {k: round(float(v), 2) for k, v in imp.items()},
           "test_scatter": {"actual": y_te.round(0).tolist(), "pred": np.round(pred_test, 0).tolist()},
           "base_value": float(expl.expected_value)},
          open(MODELS / "price_meta.json", "w"))
print(imp.head(15).round(2))
