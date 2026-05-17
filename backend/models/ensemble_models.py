"""
ensemble_models.py
==================
Implements four ensemble models for stock price prediction:
    1. Random Forest Regressor
    2. XGBoost Regressor
    3. Gradient Boosting Regressor
    4. AdaBoost Regressor
"""

import time
import numpy as np
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    AdaBoostRegressor,
)
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from config import (
    RF_N_ESTIMATORS, RF_MAX_DEPTH, RF_RANDOM_STATE,
    XGB_N_ESTIMATORS, XGB_LEARNING_RATE, XGB_MAX_DEPTH, XGB_RANDOM_STATE,
    GB_N_ESTIMATORS, GB_LEARNING_RATE, GB_MAX_DEPTH, GB_RANDOM_STATE,
    ADA_N_ESTIMATORS, ADA_LEARNING_RATE, ADA_RANDOM_STATE, ADA_BASE_MAX_DEPTH,
)
from feature_engineering import inverse_transform_predictions


def _train_model(name, model, X_train, y_train, X_test, y_test, scaler_y, feature_names):
    """Helper to train any ensemble model and return standardised results."""
    print(f"[Model] Training {name}...")
    start = time.time()
    model.fit(X_train, y_train)
    train_time = (time.time() - start) * 1000

    train_pred = inverse_transform_predictions(scaler_y, model.predict(X_train))
    test_pred = inverse_transform_predictions(scaler_y, model.predict(X_test))

    importances = {
        n: round(float(v), 6)
        for n, v in zip(feature_names, model.feature_importances_)
    }

    print(f"[Model] {name} trained in {train_time:.1f}ms")
    return {
        "name": name,
        "model": model,
        "train_pred": train_pred,
        "test_pred": test_pred,
        "feature_importances": importances,
        "train_time_ms": round(train_time, 2),
    }


def train_random_forest(X_train, y_train, X_test, y_test, scaler_y, feature_names):
    """Train Random Forest Regressor (n=100, depth=10)."""
    model = RandomForestRegressor(
        n_estimators=RF_N_ESTIMATORS, max_depth=RF_MAX_DEPTH,
        random_state=RF_RANDOM_STATE, n_jobs=-1,
    )
    return _train_model("Random Forest", model, X_train, y_train, X_test, y_test, scaler_y, feature_names)


def train_xgboost(X_train, y_train, X_test, y_test, scaler_y, feature_names):
    """Train XGBoost Regressor (n=100, lr=0.1, depth=6)."""
    model = XGBRegressor(
        n_estimators=XGB_N_ESTIMATORS, learning_rate=XGB_LEARNING_RATE,
        max_depth=XGB_MAX_DEPTH, random_state=XGB_RANDOM_STATE, verbosity=0,
    )
    return _train_model("XGBoost", model, X_train, y_train, X_test, y_test, scaler_y, feature_names)


def train_gradient_boosting(X_train, y_train, X_test, y_test, scaler_y, feature_names):
    """Train Gradient Boosting Regressor (n=100, lr=0.1, depth=4)."""
    model = GradientBoostingRegressor(
        n_estimators=GB_N_ESTIMATORS, learning_rate=GB_LEARNING_RATE,
        max_depth=GB_MAX_DEPTH, random_state=GB_RANDOM_STATE,
    )
    return _train_model("Gradient Boosting", model, X_train, y_train, X_test, y_test, scaler_y, feature_names)


def train_adaboost(X_train, y_train, X_test, y_test, scaler_y, feature_names):
    """Train AdaBoost Regressor (n=100, lr=0.1, base=DecisionTree depth=3)."""
    base = DecisionTreeRegressor(max_depth=ADA_BASE_MAX_DEPTH)
    model = AdaBoostRegressor(
        estimator=base, n_estimators=ADA_N_ESTIMATORS,
        learning_rate=ADA_LEARNING_RATE, random_state=ADA_RANDOM_STATE,
    )
    return _train_model("AdaBoost", model, X_train, y_train, X_test, y_test, scaler_y, feature_names)


def run_all_ensemble_models(X_train, y_train, X_test, y_test, scaler_y, feature_names):
    """Train all four ensemble models and return results dict."""
    results = {}
    results["random_forest"] = train_random_forest(X_train, y_train, X_test, y_test, scaler_y, feature_names)
    results["xgboost"] = train_xgboost(X_train, y_train, X_test, y_test, scaler_y, feature_names)
    results["gradient_boosting"] = train_gradient_boosting(X_train, y_train, X_test, y_test, scaler_y, feature_names)
    results["adaboost"] = train_adaboost(X_train, y_train, X_test, y_test, scaler_y, feature_names)
    print("[Model] All 4 ensemble models trained successfully.")
    return results
