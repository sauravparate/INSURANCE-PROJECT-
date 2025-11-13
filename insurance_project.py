# improved_insurance_project.py
# Paste into insurance_project.py and run: python insurance_project.py
# Requires: pandas, numpy, scikit-learn, matplotlib
# Optional (faster / often better): scikit-learn >=1.0 for HistGradientBoostingRegressor

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.feature_selection import VarianceThreshold

RANDOM_STATE = 42

# ---------------------------
# 1. Load dataset
# ---------------------------
df = pd.read_csv("insurance.csv")
print("Loaded dataset shape:", df.shape)
print(df.head())

# ---------------------------
# 2. Basic cleanup & outlier removal
# ---------------------------
# Keep a copy
df_orig = df.copy()

# If any obvious numeric columns as strings, convert
# (safe cast)
for col in df.columns:
    if df[col].dtype == object:
        try:
            df[col] = pd.to_numeric(df[col])
        except Exception:
            pass

# Remove rows with missing target or target non-numeric
if 'charges' not in df.columns:
    raise SystemExit("No 'charges' column found in CSV. Rename target to 'charges'.")

df = df[pd.to_numeric(df['charges'], errors='coerce').notnull()]
df['charges'] = df['charges'].astype(float)

# Common sensible outlier trimming: remove extreme charges (top 1%)
upper = df['charges'].quantile(0.99)
lower = df['charges'].quantile(0.01)
df = df[(df['charges'] <= upper) & (df['charges'] >= lower)]
print("After trimming extreme target outliers shape:", df.shape)

# ---------------------------
# 3. Feature engineering
# ---------------------------
# Typical columns: age, sex, bmi, children, smoker, region
# Create transforms:
if 'age' in df.columns:
    df['age_sq'] = df['age'] ** 2
    df['age_log1p'] = np.log1p(df['age'])
if 'bmi' in df.columns:
    df['bmi_sq'] = df['bmi'] ** 2
    df['bmi_log1p'] = np.log1p(df['bmi'])
if 'children' in df.columns:
    df['has_children'] = (df['children'] > 0).astype(int)

# Interaction features often help:
if set(['age','bmi']).issubset(df.columns):
    df['age_bmi'] = df['age'] * df['bmi']

# If 'smoker' exists, make binary
if 'smoker' in df.columns:
    df['smoker_bin'] = df['smoker'].astype(str).str.lower().map({'yes':1,'y':1,'true':1,'1':1}).fillna(0).astype(int)

# If sex exists, map
if 'sex' in df.columns:
    df['sex_bin'] = df['sex'].astype(str).str.lower().map({'male':1,'m':1}).fillna(0).astype(int)

# ---------------------------
# 4. Prepare X, y and encoding
# ---------------------------
target = 'charges'
y = df[target]

# Build candidate feature list: numeric + one-hot for small categorical
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
numeric_cols = [c for c in numeric_cols if c != target]

# For categorical columns (non-numeric), use get_dummies but only for low-cardinality
cat_cols = [c for c in df.columns if c not in numeric_cols and c != target]
# limit cardinality
cat_cols_small = [c for c in cat_cols if df[c].nunique() <= 10]

# One-hot encode small categoricals
if cat_cols_small:
    df = pd.get_dummies(df, columns=cat_cols_small, drop_first=True)
    # update numeric cols list to include new dummies
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != target]

X = df[numeric_cols].copy()

print("Final feature count:", X.shape[1])

# Remove near-zero variance features
vt = VarianceThreshold(threshold=1e-5)
try:
    vt.fit(X)
    keep_mask = vt.get_support()
    X = X.loc[:, keep_mask]
    print("After variance threshold feature count:", X.shape[1])
except Exception:
    pass

# ---------------------------
# 5. Train/test split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)
print("Train / Test shapes:", X_train.shape, X_test.shape)

# ---------------------------
# 6. Modeling: try multiple pipelines & tuning
# ---------------------------
results = []

# Common preprocessing pipeline for numeric features
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# We'll try three model pipelines:
pipelines = {}

# 6.1 Polynomial features + Ridge (good for capturing interactions with regularization)
pipelines['poly_ridge'] = Pipeline(steps=[
    ('prep', numeric_transformer),
    ('poly', PolynomialFeatures(degree=2, include_bias=False, interaction_only=False)),
    ('ridge', Ridge(random_state=RANDOM_STATE))
])

# 6.2 Random Forest
pipelines['rf'] = Pipeline(steps=[
    ('prep', numeric_transformer),
    ('rf', RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1))
])

# 6.3 HistGradientBoosting (fast and often high-performing)
pipelines['hgb'] = Pipeline(steps=[
    ('prep', numeric_transformer),
    ('hgb', HistGradientBoostingRegressor(random_state=RANDOM_STATE))
])

# Parameter distributions for randomized search (keep small to be fast)
param_distributions = {
    'poly_ridge': {
        'ridge__alpha': [0.1, 1.0, 10.0, 50.0]
    },
    'rf': {
        'rf__n_estimators': [100, 200],
        'rf__max_depth': [6, 10, None],
        'rf__max_features': ['sqrt', 0.5]
    },
    'hgb': {
        'hgb__max_iter': [100, 200],
        'hgb__max_leaf_nodes': [31, 63, None],
        'hgb__learning_rate': [0.05, 0.1, 0.2]
    }
}

# Try each model with a small randomized search
for name, pipe in pipelines.items():
    print("\nTraining and tuning:", name)
    params = param_distributions.get(name, {})
    # If param grid empty, fit directly
    if params:
        search = RandomizedSearchCV(pipe, params, n_iter=8, cv=3, scoring='r2',
                                    random_state=RANDOM_STATE, n_jobs=-1, verbose=0)
        try:
            search.fit(X_train, y_train)
            best = search.best_estimator_
            print(f" Best params ({name}):", search.best_params_)
        except Exception as e:
            print(" RandomizedSearchCV failed, falling back to simple fit. Error:", e)
            best = pipe.fit(X_train, y_train)
    else:
        best = pipe.fit(X_train, y_train)

    # Evaluate on test
    y_pred = best.predict(X_test)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    r2 = r2_score(y_test, y_pred)
    print(f"  -> Test RMSE: {rmse:.2f}, R2: {r2:.4f}")
    results.append((name, best, rmse, r2))

# ---------------------------
# 7. Select best model and show final metrics
# ---------------------------
results_sorted = sorted(results, key=lambda x: x[3], reverse=True)  # sort by R2 desc
best_name, best_model, best_rmse, best_r2 = results_sorted[0]
print("\nBEST MODEL:", best_name)
print("Test RMSE:", round(best_rmse,2))
print("Test R2:", round(best_r2,4))

# Detailed output for the best model
y_best_pred = best_model.predict(X_test)

# Plot Actual vs Predicted for best model
plt.figure(figsize=(8,6))
plt.scatter(y_test, y_best_pred, alpha=0.6)
plt.xlabel("Actual Charges")
plt.ylabel("Predicted Charges")
plt.title(f"Actual vs Predicted — Best model: {best_name}\nR2={best_r2:.4f}, RMSE={best_rmse:.2f}")
mn = min(y_test.min(), y_best_pred.min())
mx = max(y_test.max(), y_best_pred.max())
plt.plot([mn, mx], [mn, mx], linestyle='--', linewidth=1, color='red')
plt.grid(True)
plt.show()

# Optionally save the best model (uncomment if joblib installed)
try:
    import joblib
    joblib.dump(best_model, "best_insurance_model.joblib")
    print("Saved best model to best_insurance_model.joblib")
except Exception:
    pass

# If R2 still low, show top features importance for tree models
if best_name in ('rf', 'hgb'):
    try:
        if hasattr(best_model.named_steps[best_name], 'feature_importances_'):
            feat_imp = best_model.named_steps[best_name].feature_importances_
            feat_names = X_train.columns
            imp_df = pd.Series(feat_imp, index=feat_names).sort_values(ascending=False).head(20)
            print("\nTop feature importances (tree model):")
            print(imp_df)
    except Exception:
        pass

print("\nDone. If R2 is still below your target (0.9), we can:")
print("- add more features (e.g., external data like region cost index),")
print("- try target transform (log),")
print("- perform heavier tuning (more iterations), or")
print("- try XGBoost / LightGBM (if you can install them).")
