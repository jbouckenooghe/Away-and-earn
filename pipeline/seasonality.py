"""Step 5: seasonality and growth factors used by the app.

* Demand by month: number of guest reviews per month over the last three years (guests review
  after their stay, so this tracks real bookings). Normalized so the year averages 1.
* Demand by weekday: from the first 90 nights of the calendar.
* Price by season: the same listings' prices in the March, June and September 2026 snapshots.
* Yearly price growth: March -> September 2026 (similar shoulder seasons, so the season effect is small).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW, MODELS = ROOT / "raw", ROOT / "models"
FILES = {"Antwerp": "antwerp", "Ghent": "ghent", "Brussels": "brussels"}
growth = json.load(open(MODELS / "growth.json"))
out = {}
for city, f in FILES.items():
    rv = pd.read_csv(RAW / f"{f}_reviews.csv", parse_dates=["date"])
    rv = rv[(rv.date >= "2023-09-01") & (rv.date < "2026-09-01")]
    by_m = rv.groupby(rv.date.dt.month).size()
    demand = (by_m / by_m.mean()).round(3)

    cal = pd.read_csv(RAW / f"{f}_calendar.csv.gz", usecols=["date", "available"], parse_dates=["date"])
    cal = cal[cal.date < cal.date.min() + pd.Timedelta(days=90)]
    rate = cal.assign(b=cal.available.eq("f")).groupby(cal.date.dt.dayofweek)["b"].mean()
    odds = rate / (1 - rate)
    weekday = (odds / odds.mean()).round(3)

    pairs = {(p["from"][5:7], p["to"][5:7]): p for p in growth[city]["all_pairs"]}
    jun_sep = pairs.get(("06", "09"))
    mar_sep = pairs.get(("03", "09"))
    summer = round(1 / (1 + jun_sep["mean_change"]), 3) if jun_sep else 1.0
    spring = round(1 / (1 + mar_sep["mean_change"]), 3) if mar_sep else 1.0
    price_season = {m: (spring if m in (3, 4, 5) else summer if m in (6, 7, 8) else 1.0) for m in range(1, 13)}
    out[city] = {"demand_month": {int(k): float(v) for k, v in demand.items()},
                 "weekday_odds": {int(k): float(v) for k, v in weekday.items()},
                 "price_season": price_season,
                 "reviews_used": int(len(rv))}

# growth: March -> September where available; Brussels has no priced March snapshot, so it uses
# the average of Antwerp and Ghent (its only pair, June -> September, is dominated by the season)
g = {c: next(p["annualized"] for p in growth[c]["all_pairs"] if p["from"][5:7] == "03" and p["to"][5:7] == "09")
     for c in ["Antwerp", "Ghent"]}
g["Brussels"] = round((g["Antwerp"] + g["Ghent"]) / 2, 4)
for c in out:
    out[c]["annual_growth"] = g[c]
    out[c]["growth_basis"] = "Mar → Sep 2026" if c != "Brussels" else "avg. of Antwerp & Ghent"
json.dump(out, open(MODELS / "seasonality.json", "w"), indent=2)
for c, v in out.items():
    print(c, "growth", v["annual_growth"], "demand", v["demand_month"], "weekday", v["weekday_odds"], "summer price", v["price_season"][7], "spring", v["price_season"][4])
