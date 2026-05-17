"""
regression_models.py
====================
Implements five regression models for stock price prediction:
    1. Linear Regression
    2. Ridge Regression
    3. Polynomial Regression
    4. Lasso Regression
    5. Support Vector Regression (SVR)

Each model returns train/test predictions (inverse-scaled to original price)
and training time in milliseconds.
"""

import time                                    # For measuring training duration
import numpy as np                             # Numerical operations
from sklearn.linear_model import (             # Linear model family
    LinearRegression,
    Ridge,
    Lasso,
)
from sklearn.svm import SVR                    # Support Vector Regression
from sklearn.preprocessing import PolynomialFeatures  # Polynomial feature expansion
from sklearn.pipeline import Pipeline          # Model pipeline chaining

from config import (                           # Centralised hyperparameters
    RIDGE_ALPHA,
    LASSO_ALPHA,
    POLY_DEGREE,
    SVR_KERNEL,
    SVR_C,
    SVR_GAMMA,
    SVR_EPSILON,
)
from feature_engineering import inverse_transform_predictions  # Scale back to INR


def train_linear_regression(X_train, y_train, X_test, y_test, scaler_y) -> dict:
    """
    Train a simple Linear Regression model.

    Args:
        X_train:  Scaled training features (numpy array).
        y_train:  Scaled training target (numpy array).
        X_test:   Scaled testing features (numpy array).
        y_test:   Scaled testing target (numpy array).
        scaler_y: Fitted StandardScaler for the target variable.

    Returns:
        Dictionary with model, train/test predictions (original scale),
        and training time in milliseconds.
    """
    print("[Model] Training Linear Regression...")
    model = LinearRegression()                 # No hyperparameters needed

    start = time.time()                        # Start timer
    model.fit(X_train, y_train)                # Fit on scaled training data
    train_time = (time.time() - start) * 1000  # Convert to milliseconds

    # ── Generate predictions (scaled) ─────────────────────────────────
    train_pred_scaled = model.predict(X_train)  # Predictions on training set
    test_pred_scaled = model.predict(X_test)    # Predictions on test set

    # ── Inverse transform to original price scale ─────────────────────
    train_pred = inverse_transform_predictions(scaler_y, train_pred_scaled)
    test_pred = inverse_transform_predictions(scaler_y, test_pred_scaled)

    print(f"[Model] Linear Regression trained in {train_time:.1f}ms")

    return {
        "name": "Linear Regression",          # Display name
        "model": model,                        # Fitted model object
        "train_pred": train_pred,              # Train preds (original scale)
        "test_pred": test_pred,                # Test preds (original scale)
        "train_time_ms": round(train_time, 2), # Training duration
    }


def train_ridge_regression(X_train, y_train, X_test, y_test, scaler_y) -> dict:
    """
    Train Ridge Regression with L2 regularisation.

    Args:
        X_train:  Scaled training features.
        y_train:  Scaled training target.
        X_test:   Scaled testing features.
        y_test:   Scaled testing target.
        scaler_y: Fitted StandardScaler for target.

    Returns:
        Dictionary with model, predictions, coefficients, and training time.
    """
    print("[Model] Training Ridge Regression...")
    model = Ridge(alpha=RIDGE_ALPHA)           # L2 regularisation with alpha=1.0

    start = time.time()                        # Start timer
    model.fit(X_train, y_train)                # Fit on training data
    train_time = (time.time() - start) * 1000  # Convert to ms

    # ── Predictions ───────────────────────────────────────────────────
    train_pred_scaled = model.predict(X_train)  # Train predictions (scaled)
    test_pred_scaled = model.predict(X_test)    # Test predictions (scaled)

    train_pred = inverse_transform_predictions(scaler_y, train_pred_scaled)
    test_pred = inverse_transform_predictions(scaler_y, test_pred_scaled)

    # ── Store coefficients for analysis ───────────────────────────────
    coefficients = model.coef_.tolist()         # Feature weight vector

    print(f"[Model] Ridge Regression trained in {train_time:.1f}ms")

    return {
        "name": "Ridge Regression",
        "model": model,
        "train_pred": train_pred,
        "test_pred": test_pred,
        "coefficients": coefficients,          # Feature importance proxy
        "train_time_ms": round(train_time, 2),
    }


def train_polynomial_regression(X_train, y_train, X_test, y_test, scaler_y) -> dict:
    """
    Train Polynomial Regression (degree 2) using a pipeline.
    PolynomialFeatures is applied AFTER StandardScaling (data is already scaled).

    Args:
        X_train:  Scaled training features.
        y_train:  Scaled training target.
        X_test:   Scaled testing features.
        y_test:   Scaled testing target.
        scaler_y: Fitted StandardScaler for target.

    Returns:
        Dictionary with pipeline, predictions, and training time.
    """
    print("[Model] Training Polynomial Regression (degree=2)...")

    # ── Build pipeline: Poly features → Linear Regression ─────────────
    pipeline = Pipeline([
        ("poly", PolynomialFeatures(degree=POLY_DEGREE, include_bias=False)),
        ("linear", LinearRegression()),        # Fit linear model on expanded features
    ])

    start = time.time()                        # Start timer
    pipeline.fit(X_train, y_train)             # Fit pipeline on training data
    train_time = (time.time() - start) * 1000  # Convert to ms

    # ── Predictions ───────────────────────────────────────────────────
    train_pred_scaled = pipeline.predict(X_train)  # Train predictions
    test_pred_scaled = pipeline.predict(X_test)    # Test predictions

    train_pred = inverse_transform_predictions(scaler_y, train_pred_scaled)
    test_pred = inverse_transform_predictions(scaler_y, test_pred_scaled)

    print(f"[Model] Polynomial Regression trained in {train_time:.1f}ms")

    return {
        "name": "Polynomial Regression",
        "model": pipeline,                     # Full pipeline object
        "train_pred": train_pred,
        "test_pred": test_pred,
        "train_time_ms": round(train_time, 2),
    }


def train_lasso_regression(X_train, y_train, X_test, y_test, scaler_y, feature_names) -> dict:
    """
    Train Lasso Regression with L1 regularisation (feature selection).

    Args:
        X_train:       Scaled training features.
        y_train:       Scaled training target.
        X_test:        Scaled testing features.
        y_test:        Scaled testing target.
        scaler_y:      Fitted StandardScaler for target.
        feature_names: List of feature name strings.

    Returns:
        Dictionary with model, predictions, selected feature coefficients,
        and training time.
    """
    print("[Model] Training Lasso Regression...")
    model = Lasso(alpha=LASSO_ALPHA, max_iter=10000)  # L1 regularisation, alpha=0.01

    start = time.time()                        # Start timer
    model.fit(X_train, y_train)                # Fit on training data
    train_time = (time.time() - start) * 1000  # Convert to ms

    # ── Predictions ───────────────────────────────────────────────────
    train_pred_scaled = model.predict(X_train)
    test_pred_scaled = model.predict(X_test)

    train_pred = inverse_transform_predictions(scaler_y, train_pred_scaled)
    test_pred = inverse_transform_predictions(scaler_y, test_pred_scaled)

    # ── Extract coefficients with feature names ───────────────────────
    coef_dict = {
        name: round(float(coef), 6)            # Map feature name → coefficient
        for name, coef in zip(feature_names, model.coef_)
    }
    # ── Identify features selected by Lasso (non-zero coefficients) ──
    selected = {k: v for k, v in coef_dict.items() if v != 0.0}

    print(f"[Model] Lasso Regression trained in {train_time:.1f}ms")
    print(f"[Model] Lasso selected {len(selected)}/{len(feature_names)} features")

    return {
        "name": "Lasso Regression",
        "model": model,
        "train_pred": train_pred,
        "test_pred": test_pred,
        "coefficients": coef_dict,             # All coefficients
        "selected_features": selected,         # Non-zero coefficients only
        "train_time_ms": round(train_time, 2),
    }


def train_svr(X_train, y_train, X_test, y_test, scaler_y) -> dict:
    """
    Train Support Vector Regression with RBF kernel.

    Args:
        X_train:  Scaled training features.
        y_train:  Scaled training target.
        X_test:   Scaled testing features.
        y_test:   Scaled testing target.
        scaler_y: Fitted StandardScaler for target.

    Returns:
        Dictionary with model, predictions, and training time.
    """
    print("[Model] Training SVR (RBF kernel)...")

    model = SVR(
        kernel=SVR_KERNEL,                     # RBF kernel
        C=SVR_C,                               # Regularisation parameter (100)
        gamma=SVR_GAMMA,                       # Kernel coefficient (0.1)
        epsilon=SVR_EPSILON,                   # Epsilon-tube width (0.1)
    )

    start = time.time()                        # Start timer
    model.fit(X_train, y_train)                # Fit on training data
    train_time = (time.time() - start) * 1000  # Convert to ms

    # ── Predictions ───────────────────────────────────────────────────
    train_pred_scaled = model.predict(X_train)
    test_pred_scaled = model.predict(X_test)

    train_pred = inverse_transform_predictions(scaler_y, train_pred_scaled)
    test_pred = inverse_transform_predictions(scaler_y, test_pred_scaled)

    print(f"[Model] SVR trained in {train_time:.1f}ms")

    return {
        "name": "SVR",
        "model": model,
        "train_pred": train_pred,
        "test_pred": test_pred,
        "train_time_ms": round(train_time, 2),
    }


def run_all_regression_models(X_train, y_train, X_test, y_test, scaler_y, feature_names) -> dict:
    """
    Train and evaluate all five regression models.

    Args:
        X_train:       Scaled training features.
        y_train:       Scaled training target.
        X_test:        Scaled testing features.
        y_test:        Scaled testing target.
        scaler_y:      Fitted StandardScaler for target.
        feature_names: List of feature name strings.

    Returns:
        Dictionary keyed by model slug with results for each model.
    """
    results = {}                               # Accumulator for all model results

    # ── Train each regression model ───────────────────────────────────
    results["linear"] = train_linear_regression(
        X_train, y_train, X_test, y_test, scaler_y
    )
    results["ridge"] = train_ridge_regression(
        X_train, y_train, X_test, y_test, scaler_y
    )
    results["polynomial"] = train_polynomial_regression(
        X_train, y_train, X_test, y_test, scaler_y
    )
    results["lasso"] = train_lasso_regression(
        X_train, y_train, X_test, y_test, scaler_y, feature_names
    )
    results["svr"] = train_svr(
        X_train, y_train, X_test, y_test, scaler_y
    )

    print(f"[Model] All 5 regression models trained successfully.")
    return results
