"""Step 6: small files the app needs (neighborhood centers, a data sample, map shapes)."""
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
WORK, RAW, DATA = ROOT / "work", ROOT / "raw", ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)
CENTER = {"Antwerp": (51.2211, 4.3997), "Ghent": (51.0543, 3.7212), "Brussels": (50.8467, 4.3525)}
FILES = {"Antwerp": "antwerp", "Ghent": "ghent", "Brussels": "brussels"}

df = pd.read_parquet(WORK / "listings_clean.parquet")


def km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return float(6371 * 2 * np.arcsin(np.sqrt(a)))


hoods = {}
for city, f in FILES.items():
    geo = json.load(open(RAW / f"{f}.geojson"))
    shutil.copy(RAW / f"{f}.geojson", DATA / f"{f}.geojson")
    sub = df[df.city == city]
    hoods[city] = {}
    for feat in geo["features"]:
        name = feat["properties"]["neighbourhood"]
        s = sub[sub.neighborhood == name]
        if len(s) >= 5:   # where apartments really are
            lat, lon = float(s.latitude.median()), float(s.longitude.median())
        else:             # few listings: center of the polygon's outline
            ring = np.array(feat["geometry"]["coordinates"][0][0] if feat["geometry"]["type"] == "MultiPolygon" else feat["geometry"]["coordinates"][0])
            lon, lat = float(ring[:, 0].mean()), float(ring[:, 1].mean())
        hoods[city][name] = {"lat": round(lat, 5), "lon": round(lon, 5), "km": round(km(lat, lon, *CENTER[city]), 2),
                             "n": int(len(s)), "median_price": float(s.price.median()) if len(s) else None}
json.dump(hoods, open(DATA / "neighborhoods.json", "w"), indent=1)

sample = df.sample(400, random_state=1)[["city", "neighborhood", "property_group", "km_to_center", "bedrooms", "bathrooms_n", "accommodates",
                                          "review_scores_rating", "am_dishwasher", "am_washing_machine", "am_balcony_or_terrace",
                                          "estimated_occupancy_l365d", "price"]]
sample.columns = ["city", "neighborhood", "type", "km_to_center", "bedrooms", "bathrooms", "guests", "rating",
                  "dishwasher", "washing_machine", "balcony", "nights_booked_last_year", "price_per_night"]
sample["km_to_center"] = sample["km_to_center"].round(2)
sample.to_csv(DATA / "sample_clean.csv", index=False)

summary = {"n_by_city": df.city.value_counts().to_dict(),
           "price_quantiles": {c: df[df.city == c].price.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(0).tolist() for c in FILES},
           "price_hist": {c: np.histogram(df[df.city == c].price.clip(upper=500), bins=np.arange(0, 525, 25))[0].tolist() for c in FILES},
           "occ_median": {c: float((df[df.city == c].estimated_occupancy_l365d / 365).median()) for c in FILES},
           "amen_share": {c: round(float(df[c].mean()), 3) for c in df.columns if c.startswith("am_")}}
json.dump(summary, open(DATA / "summary.json", "w"), indent=1)
print({c: len(v) for c, v in hoods.items()}, summary["n_by_city"])
