"""Step 8: unsupervised learning (k-means), two ways.

1. Types of places: k-means on size, price, location and comfort. No labels: the algorithm finds
   groups of similar listings by itself. The app tells users which group their place belongs to.
2. Zones within each city: k-means on the coordinates only, shown as a map on the data page.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work"
MODELS = ROOT / "app" / "models" if (ROOT / "app").exists() else ROOT / "models"
SEED = 42
df = pd.read_parquet(WORK / "listings_clean.parquet")
df["occ"] = (df["estimated_occupancy_l365d"] / 365).clip(0, 1)
COMFORT = ["am_dishwasher", "am_washing_machine", "am_dryer", "am_air_conditioning", "am_balcony_or_terrace", "am_garden",
           "am_free_parking", "am_coffee_machine", "am_workspace", "am_bathtub"]

# ---------------------------------------------------------------- 1. types of places
X = pd.DataFrame({"log_price": np.log(df["price"]), "bedrooms": df["bedrooms"].fillna(1), "guests": df["accommodates"],
                  "bathrooms": df["bathrooms_n"].fillna(1), "km_to_center": np.log1p(df["km_to_center"]),
                  "house": (df["property_group"] == "House").astype(int), "comfort": df[COMFORT].sum(axis=1)})
mu, sd = X.mean(), X.std()
Z = (X - mu) / sd
scores = {}
for k in range(3, 9):
    km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(Z)
    scores[k] = {"inertia": float(km.inertia_), "silhouette": float(silhouette_score(Z, km.labels_, sample_size=3000, random_state=SEED))}
K = max(scores, key=lambda k: scores[k]["silhouette"])  # the k with the best silhouette score
km = KMeans(n_clusters=K, n_init=50, random_state=SEED).fit(Z)
df["type"] = km.labels_
cent = pd.DataFrame(km.cluster_centers_ * sd.values + mu.values, columns=X.columns)


def name(c):
    size = ("Large homes" if c.bedrooms >= 3 else "Houses" if c.house > 0.5 else "Studios & small flats" if c.bedrooms < 1.3
            else "Two-bedroom apartments")
    where = "in the center" if np.expm1(c.km_to_center) < 1.2 else "outside the center" if np.expm1(c.km_to_center) > 2.5 else "near the center"
    return f"{size} {where}"


names = [name(c) for c in cent.itertuples()]
WHERE = (" in the center", " near the center", " outside the center")
if len({next(w for w in WHERE if n.endswith(w)) for n in names}) == 1:  # location does not separate the groups
    names = [next(n[: -len(w)] for w in WHERE if n.endswith(w)) for n in names]
# keep names unique
seen = {}
for i, n in enumerate(names):
    seen[n] = seen.get(n, 0) + 1
    if seen[n] > 1:
        names[i] = n + (" (premium)" if np.exp(cent.log_price[i]) > np.exp(cent.log_price).median() else " (budget)")
profiles = []
for k in range(K):
    s = df[df.type == k]
    profiles.append({"id": k, "name": names[k], "share": round(len(s) / len(df), 3), "n": int(len(s)),
                     "median_price": float(s.price.median()), "median_occ": float(s.occ.median()),
                     "median_bedrooms": float(s.bedrooms.median()), "median_guests": float(s.accommodates.median()),
                     "median_km": round(float(s.km_to_center.median()), 2), "share_house": round(float((s.property_group == "House").mean()), 2),
                     "median_comfort": float(X.loc[s.index, "comfort"].median()),
                     "by_city": {c: int((s.city == c).sum()) for c in ["Antwerp", "Ghent", "Brussels"]}})
# 2-D picture of the groups (first two principal components)
U, S, Vt = np.linalg.svd(Z.values - Z.values.mean(0), full_matrices=False)
pc = Z.values @ Vt[:2].T
rng = np.random.default_rng(SEED)
idx = rng.choice(len(df), 1500, replace=False)
types = {"features": list(X.columns), "mean": mu.round(5).to_dict(), "std": sd.round(5).to_dict(),
         "centers": km.cluster_centers_.round(5).tolist(), "profiles": profiles, "k_scores": scores, "k": K,
         "pca": {"x": pc[idx, 0].round(3).tolist(), "y": pc[idx, 1].round(3).tolist(), "type": df["type"].values[idx].tolist()},
         "comfort_features": COMFORT}

# ---------------------------------------------------------------- 2. zones within each city (location only)
zones = {}
for city, k in {"Antwerp": 10, "Ghent": 8, "Brussels": 12}.items():
    s = df[df.city == city]
    kz = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(s[["latitude", "longitude"]] * [1, np.cos(np.radians(51))])
    lab = kz.labels_
    zs = [{"zone": int(z), "n": int((lab == z).sum()), "median_price": float(s.price[lab == z].median()),
           "lat": float(s.latitude[lab == z].mean()), "lon": float(s.longitude[lab == z].mean())} for z in range(k)]
    zones[city] = {"points": {"lat": s.latitude.round(5).tolist(), "lon": s.longitude.round(5).tolist(), "zone": lab.tolist(),
                              "price": s.price.round(0).tolist()}, "zones": zs}
json.dump({"types": types, "zones": zones}, open(MODELS / "clusters.json", "w"))
print({k: round(v["silhouette"], 3) for k, v in scores.items()})
for p in profiles:
    print(p["name"], p["n"], p["median_price"], round(p["median_occ"], 2), p["median_bedrooms"], p["median_km"], p["share_house"], p["by_city"])
