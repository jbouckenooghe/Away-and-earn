"""Prediction logic behind the Away & Earn app.

Expected earnings for a trip = sum over the nights away of
    predicted price per night  x  chance that night gets booked
where
    price per night  = price model (LightGBM regression)
                       x seasonal price factor (from the March / June / September snapshots)
                       x yearly price growth, pro-rated to the trip date
    booking chance   = booking model (LightGBM classification)
                       adjusted for the month (guest reviews per month) and weekday (calendar)
"""
import json
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
M, D = HERE / "models", HERE / "data"
SNAPSHOT = date(2026, 9, 25)


@lru_cache
def load():
    price = lgb.Booster(model_file=str(M / "price_lgbm.txt"))
    book = lgb.Booster(model_file=str(M / "booking_lgbm.txt"))
    meta = {
        "price": json.load(open(M / "price_meta.json")),
        "booking": json.load(open(M / "booking_meta.json")),
        "season": json.load(open(M / "seasonality.json"))["cities"],
        "events": json.load(open(M / "seasonality.json"))["events"],
        "growth": json.load(open(M / "growth.json")),
        "hoods": json.load(open(D / "neighborhoods.json")),
        "summary": json.load(open(D / "summary.json")),
        "prep": json.load(open(D / "prep_stats.json")),
    }
    return price, book, meta


AMENITIES = json.load(open(D / "prep_stats.json"))["amenities"]  # label -> column
TOP_AMENITIES = ["Wifi", "Kitchen", "Dishwasher", "Washing machine", "Balcony or terrace", "Free parking", "Air conditioning", "Self check-in"]


CENTER = {"Antwerp": (51.2211, 4.3997), "Ghent": (51.0543, 3.7212), "Brussels": (50.8467, 4.3525)}


def km_between(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return float(6371 * 2 * np.arcsin(np.sqrt(a)))


def make_rows(apts: list[dict]) -> pd.DataFrame:
    """Turn the app's inputs into model feature rows. Uses the exact coordinates when the address
    was found, otherwise the typical location of the neighborhood's listings."""
    _, _, meta = load()
    cats = meta["price"]["categories"]
    rows = []
    for a in apts:
        h = meta["hoods"][a["city"]][a["neighborhood"]]
        lat, lon = a.get("lat") or h["lat"], a.get("lon") or h["lon"]
        r = {"city": a["city"], "neighborhood": a["neighborhood"], "property_group": a["type"],
             "latitude": lat, "longitude": lon, "km_to_center": km_between(lat, lon, *CENTER[a["city"]]), "accommodates": a["guests"], "bedrooms": a["bedrooms"], "beds": a["beds"],
             "bathrooms_n": a["bathrooms"], "min_nights": a["min_nights"], "review_scores_rating": a["rating"]}
        for label, col in AMENITIES.items():
            r[col] = int(label in a["amenities"])
        rows.append(r)
    df = pd.DataFrame(rows)
    for c, values in cats.items():
        df[c] = pd.Categorical(df[c], categories=values)
    return df


@lru_cache
def load_bootstrap():
    n = json.load(open(M / "bootstrap" / "info.json"))["n"]
    return [(lgb.Booster(model_file=str(M / "bootstrap" / f"price_{i}.txt")),
             lgb.Booster(model_file=str(M / "bootstrap" / f"booking_{i}.txt"))) for i in range(n)]


def nightly_price(df: pd.DataFrame, model=None) -> np.ndarray:
    price, _, meta = load()
    return (model or price).predict(df[meta["price"]["features"]])


def base_booking(df: pd.DataFrame, price_now: np.ndarray, model=None) -> np.ndarray:
    _, book, meta = load()
    X = df.copy()
    X["price"] = price_now
    return (model or book).predict(X[meta["booking"]["features"]])


def nights(start: date, end: date) -> list[date]:
    return [start + timedelta(days=i) for i in range(max(0, (end - start).days))]


def trip(apts: list[dict], start: date, end: date, models=None):
    """Expected earnings for one or more apartment variants over the same trip.
    Returns one dict per apartment, with a night-by-night breakdown."""
    _, _, meta = load()
    df = make_rows(apts)
    pm, bm = models or (None, None)
    p_now = nightly_price(df, pm)
    b_now = base_booking(df, p_now, bm)
    ns = nights(start, end)
    out = []
    for i, a in enumerate(apts):
        s = meta["season"][a["city"]]
        g = s["annual_growth"]
        per = []
        for d in ns:
            years = max(0.0, (d - SNAPSHOT).days / 365)
            price = p_now[i] * s["price_season"][str(d.month)] * (1 + g) ** years
            wk = str(min((d.timetuple().tm_yday - 1) // 7, 51))
            odds = b_now[i] / (1 - b_now[i]) * s["demand_week"][wk] * s["weekday_odds"][str(d.weekday())]
            prob = float(np.clip(odds / (1 + odds), 0.02, 0.95))
            event = next((e["name"] for e in meta["events"] if e["city"] == a["city"] and e["start"] <= d.isoformat() <= e["end"]), None)
            per.append({"date": d, "price": float(price), "prob": prob, "earn": float(price * prob),
                        "busy": int(wk) in s["busy_weeks"], "event": event})
        nd = pd.DataFrame(per)
        out.append({"price_now": float(p_now[i]), "book_now": float(b_now[i]), "nights": nd,
                    "income": float(nd["earn"].sum()) if len(nd) else 0.0,
                    "avg_price": float(nd["price"].mean()) if len(nd) else float(p_now[i]),
                    "avg_prob": float(nd["prob"].mean()) if len(nd) else float(b_now[i]),
                    "growth": g, "years_ahead": max(0.0, (start - SNAPSHOT).days / 365)})
    return out


# changes a host can make without renovating, and how to phrase them
QUICK_WINS = {"Wifi": "Add wifi", "Kitchen": "Equip the kitchen", "Dishwasher": "Add a dishwasher", "Washing machine": "Add a washing machine",
              "Dryer": "Add a dryer", "Air conditioning": "Add (portable) air conditioning", "Heating": "Mention heating", "TV": "Add a TV",
              "Coffee machine": "Add a coffee machine", "Workspace": "Set up a workspace", "Self check-in": "Offer self check-in (lockbox)",
              "Pets allowed": "Allow pets", "Crib": "Offer a crib", "Long stays allowed": "Allow long stays", "Luggage drop-off": "Offer luggage drop-off",
              "BBQ grill": "Add a BBQ", "Bikes": "Lend out bikes", "Outdoor dining area": "Set up an outdoor dining area", "EV charger": "Install an EV charger"}


def what_if(apt: dict, start: date, end: date, top: int = 4):
    """Try each realistic change, rerun both models, rank by extra income."""
    variants, labels = [], []
    for label, text in QUICK_WINS.items():
        if label not in apt["amenities"]:
            v = dict(apt, amenities=list(apt["amenities"]) + [label])
            variants.append(v); labels.append(text)
    if apt["min_nights"] > 1:
        variants.append(dict(apt, min_nights=1)); labels.append("Allow one-night stays")
    if apt["rating"] < 4.9:
        variants.append(dict(apt, rating=4.9)); labels.append("Earn great reviews (4.9★)")
    res = trip([apt] + variants, start, end)
    base = res[0]["income"]
    gains = sorted(((labels[i], r["income"] - base) for i, r in enumerate(res[1:])), key=lambda x: -x[1])
    return [g for g in gains if g[1] > 0.5][:top]


def by_neighborhood(apt: dict, start: date, end: date):
    _, _, meta = load()
    names = list(meta["hoods"][apt["city"]].keys())
    res = trip([dict(apt, neighborhood=n, lat=None, lon=None) for n in names], start, end)
    return pd.DataFrame({"neighborhood": names, "income": [r["income"] for r in res],
                         "price": [r["avg_price"] for r in res], "listings": [meta["hoods"][apt["city"]][n]["n"] for n in names]})


def explain_price(apt: dict):
    """SHAP values of the price model for this apartment, grouped for display (in € per night)."""
    price, _, meta = load()
    df = make_rows([apt])
    X = df[meta["price"]["features"]]
    contrib = price.predict(X, pred_contrib=True)[0]   # LightGBM's built-in TreeSHAP
    base, vals = float(contrib[-1]), pd.Series(contrib[:-1], index=meta["price"]["features"])
    groups = {
        "City": ["city"], "Location": ["neighborhood", "km_to_center", "latitude", "longitude"],
        "Bedrooms": ["bedrooms"], "Guests & beds": ["accommodates", "beds"], "Bathrooms": ["bathrooms_n"],
        "Property type": ["property_group"], "Minimum stay": ["min_nights"], "Guest rating": ["review_scores_rating"],
        "Amenities": list(AMENITIES.values()),
    }
    parts = {k: float(vals[v].sum()) for k, v in groups.items()}
    return base, parts


def precision_band(apt: dict, start: date, end: date, coverage: float = 0.8):
    """Rerun the trip with the 15 bootstrap models; return the low/high multipliers of the middle 80%."""
    incomes = np.array([trip([apt], start, end, models=m)[0]["income"] for m in load_bootstrap()])
    med = np.median(incomes)
    if med <= 0:
        return 1.0, 1.0
    q = (1 - coverage) / 2
    return float(np.quantile(incomes, q) / med), float(np.quantile(incomes, 1 - q) / med)


def apply_changes(apt: dict, labels: list[str]) -> dict:
    """Apply the what-if changes the user clicked."""
    out = dict(apt, amenities=list(apt["amenities"]))
    inv = {v: k for k, v in QUICK_WINS.items()}
    for l in labels:
        if l in inv and inv[l] not in out["amenities"]:
            out["amenities"].append(inv[l])
        elif l == "Allow one-night stays":
            out["min_nights"] = 1
        elif l == "Earn great reviews (4.9★)":
            out["rating"] = 4.9
    return out


# ---------------------------------------------------------------- address -> location
@lru_cache
def geo(city: str):
    return json.load(open(D / f"{city.lower()}.geojson"))


def _inside(lon, lat, ring):
    """Ray casting: is the point inside this polygon ring?"""
    inside, j = False, len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if (yi > lat) != (yj > lat) and lon < (xj - xi) * (lat - yi) / (yj - yi + 1e-12) + xi:
            inside = not inside
        j = i
    return inside


def neighborhood_of(city: str, lat: float, lon: float):
    for f in geo(city)["features"]:
        g = f["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        if any(_inside(lon, lat, p[0]) for p in polys):
            return f["properties"]["neighbourhood"]
    return None


@lru_cache(maxsize=256)
_GEO_CACHE = {}


def geocode(address: str, city: str):
    """Find the address. Tries three free map services in turn, because one of them can be
    busy or can block requests from shared cloud servers. Returns (lat, lon, label) or None."""
    import requests
    key = (address.lower(), city)
    if key in _GEO_CACHE:  # only successful lookups are remembered, so a failure is retried next time
        return _GEO_CACHE[key]
    q = f"{address}, {city}, Belgium"
    ua = {"User-Agent": "away-and-earn/1.0 (Vlerick student project; github.com/jbouckenooghe/Away-and-earn)"}
    tries = [
        ("https://nominatim.openstreetmap.org/search",
         {"q": q, "format": "json", "limit": 1, "countrycodes": "be"},
         lambda j: (float(j[0]["lat"]), float(j[0]["lon"]), j[0].get("display_name", "")) if j else None),
        ("https://photon.komoot.io/api/",
         {"q": q, "limit": 1, "bbox": "2.5,49.4,6.5,51.6"},
         lambda j: (j["features"][0]["geometry"]["coordinates"][1], j["features"][0]["geometry"]["coordinates"][0],
                    j["features"][0]["properties"].get("name", "")) if j.get("features") else None),
        ("https://geocode.arcgis.com/arcgis/rest/services/World/GeocodeServer/findAddressCandidates",
         {"SingleLine": q, "f": "json", "maxLocations": 1, "countryCode": "BEL"},
         lambda j: (j["candidates"][0]["location"]["y"], j["candidates"][0]["location"]["x"],
                    j["candidates"][0].get("address", "")) if j.get("candidates") and j["candidates"][0].get("score", 0) >= 80 else None),
    ]
    for url, params, parse in tries:
        try:
            r = requests.get(url, params=params, headers=ua, timeout=6)
            print(f"[geocode] {url.split('/')[2]} -> HTTP {r.status_code}", flush=True)
            if r.status_code == 200:
                hit = parse(r.json())
                if hit:
                    _GEO_CACHE[key] = (float(hit[0]), float(hit[1]), hit[2])
                    return _GEO_CACHE[key]
        except Exception as e:
            print(f"[geocode] {url.split('/')[2]} -> {type(e).__name__}: {e}", flush=True)
    return None


# ---------------------------------------------------------------- k-means: which type of place?
@lru_cache
def clusters():
    return json.load(open(M / "clusters.json"))


def place_type(apt: dict, price: float):
    t = clusters()["types"]
    lat, lon = apt.get("lat"), apt.get("lon")
    if lat is None:
        h = load()[2]["hoods"][apt["city"]][apt["neighborhood"]]
        lat, lon = h["lat"], h["lon"]
    comfort = sum(1 for col in t["comfort_features"] if any(AMENITIES[l] == col for l in apt["amenities"]))
    x = {"log_price": np.log(price), "bedrooms": apt["bedrooms"], "guests": apt["guests"], "bathrooms": apt["bathrooms"],
         "km_to_center": np.log1p(km_between(lat, lon, *CENTER[apt["city"]])), "house": int(apt["type"] == "House"), "comfort": comfort}
    z = np.array([(x[f] - t["mean"][f]) / t["std"][f] for f in t["features"]])
    k = int(np.argmin(((np.array(t["centers"]) - z) ** 2).sum(axis=1)))
    return t["profiles"][k]
