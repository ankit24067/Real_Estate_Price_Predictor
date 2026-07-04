# 🏠 Real Estate Price Predictor

> **Phase 1 Major Project** — ML Learning Journey
> Predicting California house prices and benchmarking multiple regression models.

## What this project does
Loads the real **California Housing** dataset (20,640 houses, 8 features) and predicts
median house value. It benchmarks several regression models on the same train/test
split using a consistent scorecard (MAE, RMSE, R²).

## Highlight: Linear Regression built FROM SCRATCH
Beyond using scikit-learn, this project implements **multi-feature linear regression
with gradient descent by hand** (`fit_linear_gd`) — no ML library doing the learning.
The from-scratch model matches scikit-learn's result, proving the gradient-descent
engine works.

## Models benchmarked
| Status | Model | Module |
|--------|-------|--------|
| ✅ | Linear Regression (from scratch, gradient descent) | 1.1 |
| ✅ | Linear Regression (scikit-learn) | 1.1 |
| ⬜ | Polynomial Regression | 1.2 |
| ⬜ | Ridge (L2) | 1.3 |
| ⬜ | Lasso (L1) | 1.4 |
| ⬜ | Elastic Net | 1.5 |
| ⬜ | Support Vector Regression | 1.6 |

*(The project grows as I learn each algorithm.)*

## Pipeline
1. Load data → 2. EDA & correlation analysis → 3. Train/test split + feature scaling
(z-score) → 4. Train models → 5. Evaluate on held-out test set → 6. Leaderboard.

## Run it
```bash
pip install numpy pandas scikit-learn matplotlib
python real_estate_price_predictor.py
```

## Key skills demonstrated
- Gradient descent implemented from scratch (NumPy)
- Proper ML hygiene: train/test split, scaling fit on train only (no leakage)
- Model evaluation & comparison with multiple metrics
- Real-world dataset, end-to-end pipeline
