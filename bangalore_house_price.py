"""
Train the Bangalore house price model on house_prices_bangalore.csv and save it.

Install:  pip install scikit-learn pandas joblib
Run:      python train_model.py

Put house_prices_bangalore.csv in the same folder as this script
(D:\\Python progs\\bangalore housing). The trained model is saved there too,
as bangalore_model.joblib, for app.py / predict.py to load.

Dataset columns: area, location, bhk, bath, balcony, parking, furnishing,
property_type, age, price (price is in rupees).
"""

import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# CSV and saved model live in the same folder as this script
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(DATA_DIR, "house_prices_bangalore.csv")
MODEL_FILE = os.path.join(DATA_DIR, "bangalore_model.joblib")

# Price adjustment in rupees per sqft, added on top of the dataset's prices.
INNER_UPLIFT = 5000    # inner-city locations
OUTER_UPLIFT = 3000    # outer-city locations
INNER_CITY = {         # Whitefield, Sarjapur Road etc. now count as inner city
    "Koramangala", "Indiranagar", "Jayanagar", "JP Nagar", "BTM Layout", "HSR Layout",
    "Malleshwaram", "Rajajinagar", "Banashankari", "Hebbal",
    "Whitefield", "Sarjapur Road", "Marathahalli", "Bellandur", "KR Puram",
}   # every other location is outer city (Yelahanka, Kengeri, Electronic City, ...)

# Optional: rescale a location so its average matches a rate (rupees per sqft) BEFORE the
# uplift above is added. Leave empty unless you have a reliable rate, e.g. "Whitefield": 7500
MARKET_RATES = {"Indiranagar": 12000, "Koramangala": 10000}

# ---------- 1. Load ----------
if not os.path.exists(CSV):
    raise SystemExit(f"Dataset not found: {CSV}\nPut house_prices_bangalore.csv in that folder.")
df = pd.read_csv(CSV)
print(f"Loaded {len(df)} listings")

# ---------- 2. Clean ----------
df = df[["location", "area", "bath", "bhk", "price"]].dropna().drop_duplicates()
df["location"] = df["location"].str.strip()
df = df[(df["area"] > 0) & (df["price"] > 0)]

# Match the names the web app / predict.py send in
df = df.rename(columns={"area": "total_sqft"})
df["price"] = df["price"] / 100_000          # rupees -> lakhs (1 lakh = 100,000 rupees)
print(f"{len(df)} listings after cleaning, {df['location'].nunique()} locations")

# ---------- 2b. Market-rate calibration ----------
for loc, rate in MARKET_RATES.items():
    mask = df["location"] == loc
    if not mask.any():
        print(f"  (calibration skipped: '{loc}' is not in the dataset)")
        continue
    current = (df.loc[mask, "price"] * 100_000 / df.loc[mask, "total_sqft"]).mean()
    df.loc[mask, "price"] *= rate / current
    print(f"  {loc}: prices scaled x{rate / current:.2f} "
          f"({current:,.0f} -> {rate:,} Rs/sqft)")

# ---------- 2c. Zone uplift (Rs per sqft) ----------
uplift = np.where(df["location"].isin(INNER_CITY), INNER_UPLIFT, OUTER_UPLIFT)
df["price"] = df["price"] + uplift * df["total_sqft"] / 100_000   # result in lakhs
print(f"Added Rs {INNER_UPLIFT}/sqft (inner city) and Rs {OUTER_UPLIFT}/sqft (outer city)")

# ---------- 3. Train / test split ----------
X = df[["location", "total_sqft", "bath", "bhk"]]
y = df["price"]  # in lakhs
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


def encoder():
    return ColumnTransformer(
        [("loc", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["location"])],
        remainder="passthrough",
    )


# ---------- 4. Models (small and fast) ----------
models = {
    "Ridge (linear)": make_pipeline(encoder(), Ridge(alpha=1.0)),
    "Ridge + location x size": make_pipeline(
        ColumnTransformer([
            ("loc", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["location"]),
            ("num", StandardScaler(), ["total_sqft", "bath", "bhk"]),
        ]),
        PolynomialFeatures(degree=2, interaction_only=True, include_bias=False),
        Ridge(alpha=1.0),
    ),
    "Gradient Boosting (small)": make_pipeline(
        encoder(),
        HistGradientBoostingRegressor(
            max_iter=150, max_depth=4, learning_rate=0.05, random_state=42
        ),
    ),
}

scores = {}
for name, model in models.items():
    start = time.time()
    model.fit(X_train, y_train)
    secs = time.time() - start
    pred = model.predict(X_test)
    scores[name] = r2_score(y_test, pred)
    print(f"\n{name}")
    print(f"  Train time: {secs:.2f}s")
    print(f"  MAE : {mean_absolute_error(y_test, pred):.1f} lakhs")
    print(f"  RMSE: {np.sqrt(mean_squared_error(y_test, pred)):.1f} lakhs")
    print(f"  R^2 : {scores[name]:.3f}")

# ---------- 5. Save the better model ----------
best = max(scores, key=scores.get)
joblib.dump(
    {"model": models[best], "locations": sorted(df["location"].unique())},
    MODEL_FILE,
)
print(f"\nSaved the better model ({best}) to {os.path.abspath(MODEL_FILE)}")