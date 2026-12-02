# Task 2 — Housing Price Prediction (OLS / Ridge / Lasso)

Continuous regression on the California Housing dataset to predict `median_house_value` using OLS, Ridge (L2), and Lasso (L1) regression models.

# Project Overview

The objective of this project is to predict median house values by applying and comparing three regression algorithms. The project includes data preprocessing, feature engineering, correlation analysis, regularization, hyperparameter tuning, and model evaluation.

# Pipeline

1. Load `data/housing.csv`.
2. Handle missing values using median imputation for numerical features and most-frequent imputation for categorical features.
3. Feature engineering:
   - `rooms_per_household`
   - `bedrooms_per_room`
   - `population_per_household`
   - `log_population`
4. Generate a correlation heatmap to analyze relationships between numerical variables.
5. Standardize numerical features using `StandardScaler`.
6. Encode categorical features using `OneHotEncoder`.
7. Split the dataset into 80% training and 20% testing data.
8. Train and compare:
   - **OLS:** Linear Regression
   - **Ridge:** L2 Regularization
   - **Lasso:** L1 Regularization
9. Tune Ridge and Lasso alpha values using `GridSearchCV` (13 alpha values, 5-fold cross-validation, RMSE scoring).
10. Evaluate models using RMSE, MAE, and R².
11. Generate predicted-vs-actual plots and residual analysis.

# Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

# Results

| **Model** | **RMSE** | **MAE** | **R²** |
|:----------|---------:|--------:|-------:|
| OLS       | 69,813   | 50,493  | 0.628  |
| Ridge     | 69,830   | 50,492  | 0.628  |
| Lasso     | 69,804   | 50,478  | 0.628  |

# Model Analysis

- **Lasso** achieved the lowest RMSE (69,804) and MAE (50,478).
- Ridge and OLS produced very similar results.
- All three models achieved an R² score of approximately 0.628.
- Regularization provided only a marginal improvement over OLS.

Lasso performed slightly better on this test split, although the difference between the models was very small.

# Charts

All visualizations and evaluation outputs are saved in the `charts/` directory.

## 1. Correlation Heatmap
Shows correlations between numerical features and helps identify potential multicollinearity.

![Correlation Heatmap](charts/correlation_heatmap.png)

## 2. Predicted vs Actual
Compares actual house values with predictions from OLS, Ridge, and Lasso.

![Predicted vs Actual](charts/predicted_vs_actual.png)

## 3. Residual Analysis
Examines prediction errors to understand model performance and residual distribution.

![Residual Analysis](charts/residual_analysis.png)

## 4. Regression Summary
`charts/regression_summary.csv` contains the performance metrics of all three models.

# Key Learnings

- Regression model implementation and comparison.
- Missing value imputation and data preprocessing.
- Feature engineering and correlation analysis.
- Standardization and categorical encoding.
- L1 and L2 regularization.
- Hyperparameter tuning using GridSearchCV.
- Model evaluation and residual analysis.

# Run

- python main.py