
# ============================================================
# TASK 2: HOUSE PRICE PREDICTION USING REGRESSION
# OLS, RIDGE AND LASSO REGRESSION
# ============================================================

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "data", "housing.csv")
CHARTS_DIR = os.path.join(BASE_DIR, "charts")

os.makedirs(CHARTS_DIR, exist_ok=True)


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\n========== HOUSE PRICE PREDICTION ==========")

df = pd.read_csv(DATA_PATH)

print("\nDataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

print("\nFirst Five Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())


# ============================================================
# 3. DATA CLEANING
# ============================================================

target = "median_house_value"

# Remove rows where target is missing
df = df.dropna(subset=[target]).copy()

print("\nMissing Values After Target Cleaning:")
print(df.isnull().sum())


# ============================================================
# 4. FEATURE ENGINEERING
# ============================================================

df["rooms_per_household"] = (
    df["total_rooms"] / df["households"].replace(0, np.nan)
)

df["bedrooms_per_room"] = (
    df["total_bedrooms"] / df["total_rooms"].replace(0, np.nan)
)

df["population_per_household"] = (
    df["population"] / df["households"].replace(0, np.nan)
)

df["log_population"] = np.log1p(
    df["population"].clip(lower=0)
)

df.replace([np.inf, -np.inf], np.nan, inplace=True)

print("\nFeature Engineering Completed!")
print(df.head())


# ============================================================
# 5. CORRELATION HEATMAP
# ============================================================

numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(12, 8))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")
plt.tight_layout()

plt.savefig(
    os.path.join(CHARTS_DIR, "correlation_heatmap.png")
)

plt.show()


# ============================================================
# 6. DEFINE FEATURES AND TARGET
# ============================================================

X = df.drop(columns=[target])
y = df[target]

numeric_features = X.select_dtypes(
    include=np.number
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=np.number
).columns.tolist()

print("\nNumeric Features:", numeric_features)
print("\nCategorical Features:", categorical_features)


# ============================================================
# 7. TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# ============================================================
# 8. DATA PREPROCESSING
# ============================================================

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# ============================================================
# 9. OLS REGRESSION
# ============================================================

ols_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", LinearRegression())
    ]
)

ols_model.fit(X_train, y_train)

ols_predictions = ols_model.predict(X_test)


# ============================================================
# 10. RIDGE REGRESSION WITH GRIDSEARCHCV
# ============================================================

ridge_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", Ridge())
    ]
)

param_grid = {
    "model__alpha": np.logspace(-3, 3, 13)
}

ridge_search = GridSearchCV(
    ridge_pipeline,
    param_grid,
    cv=5,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1
)

ridge_search.fit(X_train, y_train)

best_ridge = ridge_search.best_estimator_

ridge_predictions = best_ridge.predict(X_test)

print("\nBest Ridge Alpha:", ridge_search.best_params_)


# ============================================================
# 11. LASSO REGRESSION WITH GRIDSEARCHCV
# ============================================================

lasso_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", Lasso(max_iter=20000))
    ]
)

lasso_search = GridSearchCV(
    lasso_pipeline,
    param_grid,
    cv=5,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1
)

lasso_search.fit(X_train, y_train)

best_lasso = lasso_search.best_estimator_

lasso_predictions = best_lasso.predict(X_test)

print("\nBest Lasso Alpha:", lasso_search.best_params_)


# ============================================================
# 12. MODEL EVALUATION
# ============================================================

models = {
    "OLS": ols_predictions,
    "Ridge": ridge_predictions,
    "Lasso": lasso_predictions
}

results = []

for model_name, predictions in models.items():

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    mae = mean_absolute_error(
        y_test, predictions
    )

    r2 = r2_score(
        y_test, predictions
    )

    results.append({
        "Model": model_name,
        "RMSE": rmse,
        "MAE": mae,
        "R2 Score": r2
    })

    print(f"\n{model_name} Regression Results")
    print("RMSE:", round(rmse, 2))
    print("MAE:", round(mae, 2))
    print("R2 Score:", round(r2, 4))


# ============================================================
# 13. SAVE MODEL COMPARISON
# ============================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    os.path.join(CHARTS_DIR, "regression_summary.csv"),
    index=False
)

print("\n========== MODEL COMPARISON ==========")
print(results_df)


# ============================================================
# 14. PREDICTED VS ACTUAL GRAPH
# ============================================================

plt.figure(figsize=(9, 6))

for model_name, predictions in models.items():

    plt.scatter(
        y_test,
        predictions,
        alpha=0.25,
        label=model_name
    )

min_value = min(y_test.min(), min(p.min() for p in models.values()))
max_value = max(y_test.max(), max(p.max() for p in models.values()))

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    "k--",
    label="Perfect Prediction"
)

plt.xlabel("Actual House Values")
plt.ylabel("Predicted House Values")
plt.title("Actual vs Predicted House Values")
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(CHARTS_DIR, "predicted_vs_actual.png")
)

plt.show()


# ============================================================
# 15. RESIDUAL ANALYSIS
# ============================================================

plt.figure(figsize=(9, 6))

for model_name, predictions in models.items():

    residuals = y_test - predictions

    sns.kdeplot(
        residuals,
        label=model_name,
        fill=False
    )

plt.axvline(0, color="black", linestyle="--")

plt.xlabel("Residuals")
plt.ylabel("Density")
plt.title("Residual Distribution Comparison")
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(CHARTS_DIR, "residual_analysis.png")
)

plt.show()


# ============================================================
# 16. BEST MODEL
# ============================================================

best_model_name = results_df.loc[
    results_df["RMSE"].idxmin(), "Model"
]

print("\n================================")
print("BEST MODEL:", best_model_name)
print("================================")

print("\nProject Completed Successfully!")
print("All charts and results saved in charts folder.")
