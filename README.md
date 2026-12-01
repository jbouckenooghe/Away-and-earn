# Away & Earn

**What could your apartment earn on Airbnb while you're traveling?**

You enter your travel dates, your address and what your apartment is like. The app predicts what it could earn during exactly those nights, how much of your trip that pays for, which small changes would earn you more, and why.

Built for the Machine Learning course (Vlerick, 2026) on public [Inside Airbnb](https://insideairbnb.com/get-the-data/) data for Antwerp, Ghent and Brussels.

## How it works

Expected earnings = Σ over your nights of **predicted price × chance the night gets booked**

| Model | Type | Data | Test score |
|---|---|---|---|
| Price per night | LightGBM regression | 4,416 active entire-home listings | MAE ≈ €35 (baseline €56) |
| Booking chance | LightGBM classification | realized occupancy per listing | AUC 0.70 (baseline 0.50) |

Each model was compared with a baseline, a linear model and a random forest on a 70/15/15 train/validation/test split. The winner was picked on the validation set, double-checked with 5-fold cross-validation, and the test set was used once.

On top of the models:
- **Seasonality**: demand per week from guest review dates (2023–2026), so busy weeks and events like the Gentse Feesten stand out; weekday effects from the calendar; seasonal prices from the March, June and September 2026 snapshots.
- **Price growth**: the same listings, March → September 2026, annualized (≈ 2% a year).
- **What-if recommendations**: each realistic change is run through both models and ranked by extra income.
- **SHAP** explanations for every price.
- **Your address** is looked up in OpenStreetMap (with Photon and ArcGIS as backups); the app finds the neighborhood and the exact coordinates, which are features of both models.
- **Types of places** (unsupervised): k-means groups all listings by size, price, comfort and location; the app tells you which group yours belongs to. A second k-means on coordinates shows the zones within each city.
- **Precision band**: both models retrained 15 times on bootstrap samples; the app shows the middle 80% of their estimates.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Rebuild the models

Download the Inside Airbnb files into `raw/` (see the file names in `pipeline/prep.py`), then run:

```bash
pip install scikit-learn shap pyarrow
python pipeline/prep.py
python pipeline/train_price.py
python pipeline/growth.py
python pipeline/seasonality.py
python pipeline/explore_calendar_booking.py   # the first booking approach, kept for comparison
python pipeline/train_booking.py
python pipeline/build_app_data.py
python pipeline/train_bootstrap.py
python pipeline/clustering.py
python pipeline/cross_validation.py
```

## Limitations

These are asking prices, not paid prices. Airbnb fees and cleaning costs are not included. Occupancy is Inside Airbnb's review-based estimate, which is capped at 70%. Square meters are not available. Short-term rental rules differ per city.

Photos: Unsplash (Unsplash License).
