"""Step 1: load the raw Inside Airbnb files and build one clean table of listings.

Keeps only entire homes/apartments (the app is about renting out your own place)
that look active, parses the price and amenities, and adds engineered features
such as the distance to the city center.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parent.parent / "raw"
OUT = Path(__file__).resolve().parent.parent / "work"
OUT.mkdir(exist_ok=True)

CITIES = {
    "Antwerp": {"file": "antwerp", "center": (51.2211, 4.3997)},   # Grote Markt
    "Ghent": {"file": "ghent", "center": (51.0543, 3.7212)},       # Korenmarkt
    "Brussels": {"file": "brussels", "center": (50.8467, 4.3525)},  # Grand-Place
}

# User-facing amenity -> regex on Airbnb's amenity strings
AMENITIES = {
    "Wifi": r"^wifi|pocket wifi",
    "Kitchen": r"^kitchen$",
    "Dishwasher": r"^dishwasher",
    "Washing machine": r"^washer|free washer|paid washer",
    "Dryer": r"^dryer|free dryer|paid dryer",
    "Air conditioning": r"air conditioning",
    "Heating": r"heating",
    "TV": r"^tv|hdtv",
    "Coffee machine": r"coffee maker|nespresso|espresso",
    "Workspace": r"dedicated workspace",
    "Self check-in": r"self check-in|lockbox|keypad|smart lock",
    "Elevator": r"^elevator",
    "Balcony or terrace": r"patio or balcony",
    "Garden": r"backyard",
    "Free parking": r"free parking|free street parking",
    "Paid parking": r"paid parking|paid street parking",
    "Pets allowed": r"pets allowed",
    "Crib": r"crib|pack ’n play",
    "Bathtub": r"bathtub",
    "Long stays allowed": r"long term stays allowed",
    "Luggage drop-off": r"luggage dropoff",
    "EV charger": r"ev charger",
    "BBQ grill": r"bbq grill",
    "Fireplace": r"indoor fireplace",
    "View": r"skyline view|waterfront|park view|river view|canal view",
    "Bikes": r"^bikes",
    "Sauna or hot tub": r"sauna|hot tub",
    "Outdoor dining area": r"outdoor dining area",
}
AMEN_COLS = {k: "am_" + re.sub(r"[^a-z]+", "_", k.lower()).strip("_") for k in AMENITIES}


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def property_group(t: str) -> str:
    t = str(t).lower()
    if "loft" in t:
        return "Loft"
    if any(w in t for w in ["home", "house", "townhouse", "villa", "cottage", "bungalow"]):
        return "House"
    if any(w in t for w in ["rental unit", "condo", "serviced apartment", "apartment"]):
        return "Apartment"
    return "Other"


def bathrooms(row) -> float:
    if pd.notna(row["bathrooms"]):
        return float(row["bathrooms"])
    m = re.search(r"([\d.]+)", str(row["bathrooms_text"]))
    if m:
        return float(m.group(1))
    return 0.5 if "half" in str(row["bathrooms_text"]).lower() else np.nan


def parse_price(s):
    return pd.to_numeric(s.astype(str).str.replace(r"[$,€]", "", regex=True), errors="coerce")


def clean(city: str, df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["room_type"] == "Entire home/apt"].copy()
    df["city"] = city
    df["price"] = parse_price(df["price"])
    df["bathrooms_n"] = df.apply(bathrooms, axis=1)
    lat0, lon0 = CITIES[city]["center"]
    df["km_to_center"] = haversine_km(df["latitude"], df["longitude"], lat0, lon0)
    df["property_group"] = df["property_type"].map(property_group)
    df["instant"] = (df["instant_bookable"] == "t").astype(int)
    df["superhost"] = (df["host_is_superhost"] == "t").astype(int)
    df["min_nights"] = df["minimum_nights"].clip(upper=30)
    am = df["amenities"].fillna("[]").map(lambda s: [a.lower() for a in json.loads(s)])
    for label, pat in AMENITIES.items():
        rx = re.compile(pat)
        df[AMEN_COLS[label]] = am.map(lambda lst: int(any(rx.search(a) for a in lst)))
    df["n_amenities"] = am.map(len)
    return df


def main():
    frames, stats = [], {}
    for city, cfg in CITIES.items():
        raw = pd.read_csv(RAW / f"{cfg['file']}_listings.csv.gz")
        df = clean(city, raw)
        n_entire = len(df)
        # active: has a price, a review in the last 12 months, and is not fully blocked
        df = df[df["price"].notna() & (df["number_of_reviews_ltm"] > 0) & (df["availability_365"] > 0)]
        n_active = len(df)
        lo, hi = df["price"].quantile([0.01, 0.99])
        df = df[df["price"].between(max(lo, 20), hi)]
        stats[city] = {"raw": int(len(raw)), "entire": int(n_entire), "active": int(n_active), "final": int(len(df)),
                       "price_cut": [round(float(max(lo, 20)), 2), round(float(hi), 2)]}
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    keep = ["id", "city", "neighbourhood_cleansed", "latitude", "longitude", "km_to_center", "property_group",
            "accommodates", "bedrooms", "beds", "bathrooms_n", "min_nights", "instant", "superhost",
            "review_scores_rating", "number_of_reviews", "n_amenities", "estimated_occupancy_l365d",
            "availability_365", "price"] + list(AMEN_COLS.values())
    out = out[keep].rename(columns={"neighbourhood_cleansed": "neighborhood"})
    out.to_parquet(OUT / "listings_clean.parquet", index=False)
    json.dump({"cities": stats, "amenities": AMEN_COLS}, open(OUT / "prep_stats.json", "w"), indent=2)
    print(json.dumps(stats, indent=2))
    print(out.describe().T[["mean", "min", "max"]].round(2).to_string())
    print(out.isna().mean().round(3)[lambda s: s > 0])


if __name__ == "__main__":
    main()
