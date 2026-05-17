import nbformat as nbf
import json
import os

nb = nbf.v4.new_notebook()

cells = []

# Title cell
cells.append(nbf.v4.new_markdown_cell("""# Stock Market Trend Prediction"""))

# Imports
cells.append(nbf.v4.new_markdown_cell("## 1. Import Required Libraries"))
cells.append(nbf.v4.new_code_cell("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yfinance as yf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import warnings
warnings.filterwarnings('ignore')"""))

# Config
cells.append(nbf.v4.new_markdown_cell("## 2. Configuration & Hyperparameters"))
cells.append(nbf.v4.new_code_cell("""TICKER = 'RELIANCE.NS'
TRAIN_RATIO = 0.80

# Dates
START_DATE = '2023-01-01'
END_DATE = '2026-01-01'"""))

# Data fetching
cells.append(nbf.v4.new_markdown_cell("## 3. Fetch Stock Data"))
cells.append(nbf.v4.new_code_cell("""print(f"Fetching {TICKER} data...")
df = yf.download(TICKER, start=START_DATE, end=END_DATE)
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
df = df[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
print(f"Fetched {len(df)} rows.")
df.tail()"""))

# Feature Engineering
cells.append(nbf.v4.new_markdown_cell("## 4. Feature Engineering"))
cells.append(nbf.v4.new_code_cell("""# Lag Features
for lag in [1, 2, 5]:
    df[f'Close_lag_{lag}'] = df['Close'].shift(lag)

# Rolling Means
for window in [5, 20]:
    df[f'Rolling_Mean_{window}'] = df['Close'].rolling(window=window).mean()

# Rolling Std
df['Rolling_Std_5'] = df['Close'].rolling(window=5).std()

# RSI
delta = df['Close'].diff()
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)
avg_gain = gain.rolling(14).mean()
avg_loss = loss.rolling(14).mean()
rs = avg_gain / avg_loss
df['RSI_14'] = 100 - (100 / (1 + rs))

# MACD
ema_fast = df['Close'].ewm(span=12, adjust=False).mean()
ema_slow = df['Close'].ewm(span=26, adjust=False).mean()
df['MACD'] = ema_fast - ema_slow
df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()

# Volume
df['Volume_Change_Pct'] = df['Volume'].pct_change() * 100

# Target
df['Next_Close'] = df['Close'].shift(-1)

df = df.dropna()
print(f"Data shape after feature engineering: {df.shape}")
df.tail()"""))

# Split & Scale
cells.append(nbf.v4.new_markdown_cell("## 5. Time-based Train/Test Split & Scaling"))
cells.append(nbf.v4.new_code_cell("""# Prepare X and y
feature_cols = [c for c in df.columns if c not in ['Open', 'High', 'Low', 'Close', 'Volume', 'Next_Close']]
X = df[feature_cols].values
y = df['Next_Close'].values.reshape(-1, 1)

# Time-based split
split_idx = int(len(X) * TRAIN_RATIO)
X_train_raw, X_test_raw = X[:split_idx], X[split_idx:]
y_train_raw, y_test_raw = y[:split_idx], y[split_idx:]

# Scaling
scaler_X = StandardScaler()
X_train = scaler_X.fit_transform(X_train_raw)
X_test = scaler_X.transform(X_test_raw)

scaler_y = StandardScaler()
y_train = scaler_y.fit_transform(y_train_raw).ravel()
y_test = scaler_y.transform(y_test_raw).ravel()

print(f"Train size: {len(X_train)}")
print(f"Test size: {len(X_test)}")"""))

# Metric Helper
cells.append(nbf.v4.new_markdown_cell("## 6. Metric Evaluation Helper"))
cells.append(nbf.v4.new_code_cell("""def evaluate_model(y_true, y_pred, y_train_true, y_train_pred, model_name):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    test_r2 = r2_score(y_true, y_pred)
    train_r2 = r2_score(y_train_true, y_train_pred)
    gap = train_r2 - test_r2
    
    print(f"--- {model_name} ---")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAE: {mae:.2f}")
    print(f"Train R2: {train_r2:.4f}")
    print(f"Test R2: {test_r2:.4f}")
    print(f"Gap: {gap:.4f}")
    return {'model': model_name, 'rmse': rmse, 'train_r2': train_r2, 'test_r2': test_r2, 'gap': gap}

results_list = []"""))

# Regression Models
reg_models = [
    ("Linear Regression", "from sklearn.linear_model import LinearRegression\nmodel_lr = LinearRegression()\nmodel_lr.fit(X_train, y_train)\ntrain_pred = scaler_y.inverse_transform(model_lr.predict(X_train).reshape(-1, 1)).ravel()\ntest_pred_lr = scaler_y.inverse_transform(model_lr.predict(X_test).reshape(-1, 1)).ravel()\nres = evaluate_model(y_test_raw, test_pred_lr, y_train_raw, train_pred, 'Linear Regression')\nresults_list.append(res)"),
    ("Ridge Regression", "from sklearn.linear_model import Ridge\nmodel_ridge = Ridge(alpha=1.0)\nmodel_ridge.fit(X_train, y_train)\ntrain_pred = scaler_y.inverse_transform(model_ridge.predict(X_train).reshape(-1, 1)).ravel()\ntest_pred_ridge = scaler_y.inverse_transform(model_ridge.predict(X_test).reshape(-1, 1)).ravel()\nres = evaluate_model(y_test_raw, test_pred_ridge, y_train_raw, train_pred, 'Ridge Regression')\nresults_list.append(res)"),
    ("Polynomial Regression", "from sklearn.preprocessing import PolynomialFeatures\nfrom sklearn.pipeline import Pipeline\nmodel_poly = Pipeline([('poly', PolynomialFeatures(degree=2)), ('linear', LinearRegression())])\nmodel_poly.fit(X_train, y_train)\ntrain_pred = scaler_y.inverse_transform(model_poly.predict(X_train).reshape(-1, 1)).ravel()\ntest_pred_poly = scaler_y.inverse_transform(model_poly.predict(X_test).reshape(-1, 1)).ravel()\nres = evaluate_model(y_test_raw, test_pred_poly, y_train_raw, train_pred, 'Polynomial Regression')\nresults_list.append(res)"),
    ("Lasso Regression", "from sklearn.linear_model import Lasso\nmodel_lasso = Lasso(alpha=0.01)\nmodel_lasso.fit(X_train, y_train)\ntrain_pred = scaler_y.inverse_transform(model_lasso.predict(X_train).reshape(-1, 1)).ravel()\ntest_pred_lasso = scaler_y.inverse_transform(model_lasso.predict(X_test).reshape(-1, 1)).ravel()\nres = evaluate_model(y_test_raw, test_pred_lasso, y_train_raw, train_pred, 'Lasso Regression')\nresults_list.append(res)"),
    ("Support Vector Regression (SVR)", "from sklearn.svm import SVR\nmodel_svr = SVR(kernel='rbf', C=100, gamma=0.1)\nmodel_svr.fit(X_train, y_train)\ntrain_pred = scaler_y.inverse_transform(model_svr.predict(X_train).reshape(-1, 1)).ravel()\ntest_pred_svr = scaler_y.inverse_transform(model_svr.predict(X_test).reshape(-1, 1)).ravel()\nres = evaluate_model(y_test_raw, test_pred_svr, y_train_raw, train_pred, 'SVR')\nresults_list.append(res)"),
]

for name, code in reg_models:
    cells.append(nbf.v4.new_markdown_cell(f"## {name}"))
    cells.append(nbf.v4.new_code_cell(code))

# Actual vs Predicted Regression
cells.append(nbf.v4.new_markdown_cell("## Actual vs Predicted Plot (Regression)"))
cells.append(nbf.v4.new_code_cell("""plt.figure(figsize=(14, 6))
plt.plot(df.index[split_idx:], y_test_raw, label='Actual', color='black', linewidth=2)
plt.plot(df.index[split_idx:], test_pred_lr, label='Linear', alpha=0.8)
plt.plot(df.index[split_idx:], test_pred_svr, label='SVR', alpha=0.8)
plt.title('Actual vs Predicted Closing Price (Test Set)')
plt.legend()
plt.show()"""))

# Ensemble Models
ens_models = [
    ("Random Forest Regressor", "from sklearn.ensemble import RandomForestRegressor\nmodel_rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)\nmodel_rf.fit(X_train, y_train)\ntrain_pred = scaler_y.inverse_transform(model_rf.predict(X_train).reshape(-1, 1)).ravel()\ntest_pred_rf = scaler_y.inverse_transform(model_rf.predict(X_test).reshape(-1, 1)).ravel()\nres = evaluate_model(y_test_raw, test_pred_rf, y_train_raw, train_pred, 'Random Forest')\nresults_list.append(res)"),
    ("XGBoost Regressor", "from xgboost import XGBRegressor\nmodel_xgb = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42)\nmodel_xgb.fit(X_train, y_train)\ntrain_pred = scaler_y.inverse_transform(model_xgb.predict(X_train).reshape(-1, 1)).ravel()\ntest_pred_xgb = scaler_y.inverse_transform(model_xgb.predict(X_test).reshape(-1, 1)).ravel()\nres = evaluate_model(y_test_raw, test_pred_xgb, y_train_raw, train_pred, 'XGBoost')\nresults_list.append(res)"),
    ("Gradient Boosting Regressor", "from sklearn.ensemble import GradientBoostingRegressor\nmodel_gb = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42)\nmodel_gb.fit(X_train, y_train)\ntrain_pred = scaler_y.inverse_transform(model_gb.predict(X_train).reshape(-1, 1)).ravel()\ntest_pred_gb = scaler_y.inverse_transform(model_gb.predict(X_test).reshape(-1, 1)).ravel()\nres = evaluate_model(y_test_raw, test_pred_gb, y_train_raw, train_pred, 'Gradient Boosting')\nresults_list.append(res)"),
    ("AdaBoost Regressor", "from sklearn.ensemble import AdaBoostRegressor\nfrom sklearn.tree import DecisionTreeRegressor\nmodel_ada = AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=3), n_estimators=100, random_state=42)\nmodel_ada.fit(X_train, y_train)\ntrain_pred = scaler_y.inverse_transform(model_ada.predict(X_train).reshape(-1, 1)).ravel()\ntest_pred_ada = scaler_y.inverse_transform(model_ada.predict(X_test).reshape(-1, 1)).ravel()\nres = evaluate_model(y_test_raw, test_pred_ada, y_train_raw, train_pred, 'AdaBoost')\nresults_list.append(res)"),
]

for name, code in ens_models:
    cells.append(nbf.v4.new_markdown_cell(f"## {name}"))
    cells.append(nbf.v4.new_code_cell(code))

# Feature Importances
cells.append(nbf.v4.new_markdown_cell("## Feature Importances (XGBoost)"))
cells.append(nbf.v4.new_code_cell("""importances = model_xgb.feature_importances_
indices = np.argsort(importances)
plt.figure(figsize=(10, 6))
plt.title('Feature Importances (XGBoost)')
plt.barh(range(len(indices)), importances[indices], align='center')
plt.yticks(range(len(indices)), [feature_cols[i] for i in indices])
plt.xlabel('Relative Importance')
plt.show()"""))

# Consolidated Table
cells.append(nbf.v4.new_markdown_cell("## Consolidated Metrics Comparison Table"))
cells.append(nbf.v4.new_code_cell("""results_df = pd.DataFrame(results_list)
results_df = results_df.sort_values('test_r2', ascending=False).reset_index(drop=True)
display(results_df)"""))

# RMSE Chart
cells.append(nbf.v4.new_markdown_cell("## RMSE Bar Chart"))
cells.append(nbf.v4.new_code_cell("""plt.figure(figsize=(12, 5))
sns.barplot(data=results_df.sort_values('rmse'), x='model', y='rmse', palette='viridis')
plt.xticks(rotation=45)
plt.title('Model RMSE Comparison (Lower is Better)')
plt.show()"""))

# R2 Comparison Chart
cells.append(nbf.v4.new_markdown_cell("## R² Comparison Chart (Train vs Test)"))
cells.append(nbf.v4.new_code_cell("""results_melted = results_df.melt(id_vars=['model'], value_vars=['train_r2', 'test_r2'], var_name='Split', value_name='R2 Score')
plt.figure(figsize=(12, 5))
sns.barplot(data=results_melted, x='model', y='R2 Score', hue='Split', palette='Set2')
plt.xticks(rotation=45)
plt.axhline(0.8, color='red', linestyle='--', alpha=0.5, label='Good threshold (0.8)')
plt.title('Train vs Test R² Score')
plt.legend()
plt.show()"""))

# Overfitting Analysis
cells.append(nbf.v4.new_markdown_cell("## Overfitting Analysis"))
cells.append(nbf.v4.new_code_cell("""def label_fit(gap, test_r2):
    if gap > 0.15: return 'Overfitting'
    elif test_r2 < 0.4: return 'Underfitting'
    return 'Good Fit'

results_df['fit_status'] = results_df.apply(lambda row: label_fit(row['gap'], row['test_r2']), axis=1)
display(results_df[['model', 'train_r2', 'test_r2', 'gap', 'fit_status']])"""))

# Final Recommendation
cells.append(nbf.v4.new_markdown_cell("## Final Recommendation"))
cells.append(nbf.v4.new_code_cell("""best_model = results_df.iloc[0]
print("--- FINAL RECOMMENDATION ---")
print(f"The best model is {best_model['model']} with a Test R2 of {best_model['test_r2']:.4f} and RMSE of {best_model['rmse']:.2f}.")
print(f"It shows a train-test gap of {best_model['gap']:.4f}, making it a {best_model['fit_status']}.")"""))

nb['cells'] = cells

os.makedirs('notebooks', exist_ok=True)
with open('notebooks/stock_prediction.ipynb', 'w') as f:
    nbf.write(nb, f)

print("Notebook generated successfully!")
