"""
=====================================================================
 PHASE 1 MAJOR PROJECT  -  Real Estate Price Predictor
=====================================================================
 Author : Ankit Pandey
 Goal   : Predict house prices and BENCHMARK multiple regression models.
 Dataset: California Housing (real, built into scikit-learn).

 This project GROWS as Ankit learns each regressor in Phase 1:
   [x] Module 1.1  Linear Regression        <- ADDED NOW
   [x] Linear Regression FROM SCRATCH (gradient descent, no sklearn)
   [ ] Module 1.2  Polynomial Regression    <- add later
   [ ] Module 1.3  Ridge (L2)               <- add later
   [ ] Module 1.4  Lasso (L1)               <- add later
   [ ] Module 1.5  Elastic Net              <- add later
   [ ] Module 1.6  Support Vector Regression<- add later

 Run:  python real_estate_price_predictor.py
 Needs: numpy, pandas, scikit-learn, matplotlib
=====================================================================
"""

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# =====================================================================
# 1. LOAD THE DATA
# =====================================================================
print("=" * 65)
print("STEP 1  ::  Loading the California Housing dataset")
print("=" * 65)

data = fetch_california_housing(as_frame=True)
df = data.frame                       # features + target in one DataFrame
# target 'MedHouseVal' is median house value in $100,000s
print(f"Shape: {df.shape[0]} houses, {df.shape[1]-1} features")
print("\nFeatures:", list(data.feature_names))
print("\nFirst 5 rows:")
print(df.head())


# =====================================================================
# 2. QUICK EDA  (Exploratory Data Analysis - the Phase 0 habit)
# =====================================================================
print("\n" + "=" * 65)
print("STEP 2  ::  Exploratory Data Analysis")
print("=" * 65)
print("\nSummary statistics:")
print(df.describe().round(2))

print("\nWhich features correlate most with price (MedHouseVal)?")
corr = df.corr()["MedHouseVal"].sort_values(ascending=False)
print(corr.round(3))
# -> MedInc (median income) is by far the strongest signal. Makes sense!


# =====================================================================
# 3. PREP: split features/target, train/test split, SCALE
#    (Scaling ties straight back to Module 0.2 - z-scores!)
# =====================================================================
print("\n" + "=" * 65)
print("STEP 3  ::  Train/test split + feature scaling")
print("=" * 65)

X = df.drop(columns=["MedHouseVal"]).values   # all 8 features
y = df["MedHouseVal"].values                  # the target

# 80% train / 20% test  (NEVER evaluate on data the model trained on!)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Standardize: mean 0, std 1 (z-score). Fit ONLY on train to avoid leakage.
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)        # use TRAIN's mean/std on test
print(f"Train: {X_train.shape[0]} houses | Test: {X_test.shape[0]} houses")
print("Features standardized (mean~0, std~1).")


# =====================================================================
# 4. A small scorecard helper  (Module 0.4 metrics)
# =====================================================================
def evaluate(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"  {name:32s} | MAE={mae:.3f} | RMSE={rmse:.3f} | R2={r2:.3f}")
    return {"Model": name, "MAE": mae, "RMSE": rmse, "R2": r2}


# =====================================================================
# 5. MODEL A :: Linear Regression FROM SCRATCH (gradient descent)
#    This is the Module 1.1 engine, generalised to many features.
#    Predictions:  y_hat = X @ w + b   (the dot product from 0.2!)
# =====================================================================
print("\n" + "=" * 65)
print("STEP 5  ::  Linear Regression FROM SCRATCH (gradient descent)")
print("=" * 65)


def fit_linear_gd(X, y, alpha=0.1, epochs=2000):
    n, d = X.shape
    w = np.zeros(d)          # one weight per feature
    b = 0.0
    for epoch in range(epochs):
        y_pred = X @ w + b               # current predictions
        error = y_pred - y               # (y_hat - y)
        # gradients (slope of MSE cost w.r.t. w and b)
        dw = (2 / n) * (X.T @ error)
        db = (2 / n) * error.sum()
        # step downhill
        w -= alpha * dw
        b -= alpha * db
        if epoch % 400 == 0:
            cost = np.mean(error ** 2)
            print(f"  epoch {epoch:4d} | cost(MSE) = {cost:.4f}")
    return w, b


w, b = fit_linear_gd(X_train_s, y_train, alpha=0.1, epochs=2000)
y_pred_scratch = X_test_s @ w + b
print()
results = []
results.append(evaluate("Linear Regression (scratch)", y_test, y_pred_scratch))


# =====================================================================
# 6. MODEL B :: Linear Regression via scikit-learn (the real-world way)
# =====================================================================
print("\n" + "=" * 65)
print("STEP 6  ::  Linear Regression (scikit-learn)")
print("=" * 65)

lin = LinearRegression()
lin.fit(X_train_s, y_train)
y_pred_sklearn = lin.predict(X_test_s)
results.append(evaluate("Linear Regression (sklearn)", y_test, y_pred_sklearn))
# The scratch and sklearn results should be ~identical -> proof your
# from-scratch gradient descent learned the SAME thing sklearn did. :)


# =====================================================================
# 7. RESULTS LEADERBOARD  (grows as you add more models in Phase 1)
# =====================================================================
print("\n" + "=" * 65)
print("STEP 7  ::  MODEL LEADERBOARD")
print("=" * 65)
board = pd.DataFrame(results).sort_values("R2", ascending=False)
print(board.to_string(index=False))

print("\nInterpretation:")
best = board.iloc[0]
print(f"  Best so far: {best['Model']} with R2 = {best['R2']:.3f}")
print(f"  -> It explains ~{best['R2']*100:.0f}% of the variation in house prices.")
print(f"  -> Typical error (RMSE) ~ ${best['RMSE']*100000:,.0f} (target is in $100k units).")

print("\nNEXT: add Ridge, Lasso, Elastic Net & SVR as you learn them,")
print("      then re-run to see who tops the leaderboard. ")
