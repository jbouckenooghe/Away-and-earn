"""Step 3: yearly price growth per city (the professor's tip).

For every pair of snapshots that both contain prices, take the SAME listings, compute the
median price change, and annualize it. Snapshots: March, June and September 2026
(the December 2025 snapshots and Brussels' March snapshot have no prices, so they are skipped).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW, MODELS = ROOT / "raw", ROOT / "models"
SNAPS = {"Antwerp": ["antwerp_listings_mar", "antwerp_listings_jun", "antwerp_listings"],
         "Ghent": ["ghent_listings_mar", "ghent_listings_jun", "ghent_listings"],
         "Brussels": ["brussels_listings_mar", "brussels_listings_jun", "brussels_listings"]}


def load(f):
    d = pd.read_csv(RAW / f"{f}.csv.gz", usecols=["id", "price", "last_scraped", "room_type"])
    d = d[d.room_type == "Entire home/apt"].copy()
    d["p"] = pd.to_numeric(d.price.astype(str).str.replace(r"[$,€]", "", regex=True), errors="coerce")
    return d.dropna(subset=["p"]), pd.to_datetime(d.last_scraped).min()


out = {}
for city, files in SNAPS.items():
    snaps = [s for s in (load(f) for f in files) if len(s[0]) > 0]
    pairs = []
    for i in range(len(snaps)):
        for j in range(i + 1, len(snaps)):
            (a, da), (b, db) = snaps[i], snaps[j]
            m = a.merge(b, on="id", suffixes=("_a", "_b"))
            r = np.log(m.p_b / m.p_a)
            r = r[r.between(r.quantile(0.02), r.quantile(0.98))]
            days = (db - da).days
            pairs.append({"from": str(da.date()), "to": str(db.date()), "days": int(days), "matched": int(len(r)),
                          "median_change": round(float(np.exp(r.median()) - 1), 4),
                          "mean_change": round(float(np.exp(r.mean()) - 1), 4),
                          "annualized": round(float(np.exp(r.mean() * 365 / days) - 1), 4)})
    # use the longest available span (least sensitive to short-term noise)
    best = max(pairs, key=lambda p: p["days"])
    out[city] = {"annual_growth": best["annualized"], "basis": best, "all_pairs": pairs}
    print(city, json.dumps(pairs))
json.dump(out, open(MODELS / "growth.json", "w"), indent=2)
