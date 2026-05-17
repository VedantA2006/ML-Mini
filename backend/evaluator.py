"""
evaluator.py
============
Calculates evaluation metrics for all models, performs overfitting analysis,
generates ensemble vs base model comparisons, and auto-generates the
final model recommendation.
"""

import numpy as np
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)
from config import OVERFIT_GAP_THRESHOLD, UNDERFIT_R2_THRESHOLD


def calculate_metrics(y_true, y_pred, y_train_true, y_train_pred, train_time_ms):
    """
    Calculate all evaluation metrics for a single model.

    Args:
        y_true:        Actual test values (original scale).
        y_pred:        Predicted test values (original scale).
        y_train_true:  Actual train values (original scale).
        y_train_pred:  Predicted train values (original scale).
        train_time_ms: Training duration in milliseconds.

    Returns:
        Dictionary of metric name → value.
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    test_r2 = r2_score(y_true, y_pred)
    train_r2 = r2_score(y_train_true, y_train_pred)
    gap = train_r2 - test_r2

    # Overfitting classification
    if gap > OVERFIT_GAP_THRESHOLD:
        fit_status = "Overfitting"
    elif test_r2 < UNDERFIT_R2_THRESHOLD:
        fit_status = "Underfitting"
    else:
        fit_status = "Good Fit"

    return {
        "mse": round(float(mse), 4),
        "rmse": round(float(rmse), 4),
        "mae": round(float(mae), 4),
        "r2": round(float(test_r2), 6),
        "train_r2": round(float(train_r2), 6),
        "test_r2": round(float(test_r2), 6),
        "gap": round(float(gap), 6),
        "fit_status": fit_status,
        "train_time_ms": round(float(train_time_ms), 2),
    }


def evaluate_all_models(regression_results, ensemble_results, y_train_raw, y_test_raw):
    """
    Evaluate all 9 models and attach metrics to their result dicts.

    Args:
        regression_results: Dict of regression model results.
        ensemble_results:   Dict of ensemble model results.
        y_train_raw:        Actual train prices (original scale).
        y_test_raw:         Actual test prices (original scale).

    Returns:
        Tuple of (regression_results, ensemble_results) with metrics attached.
    """
    print("[Evaluator] Evaluating all models...")

    for key, res in regression_results.items():
        res["metrics"] = calculate_metrics(
            y_test_raw, res["test_pred"],
            y_train_raw, res["train_pred"],
            res["train_time_ms"],
        )

    for key, res in ensemble_results.items():
        res["metrics"] = calculate_metrics(
            y_test_raw, res["test_pred"],
            y_train_raw, res["train_pred"],
            res["train_time_ms"],
        )

    print("[Evaluator] All models evaluated.")
    return regression_results, ensemble_results


def build_comparison_table(regression_results, ensemble_results):
    """
    Build a master comparison table for all 9 models.

    Returns:
        List of dicts, each with model name, type, and all metrics.
    """
    table = []

    for key, res in regression_results.items():
        row = {"model": res["name"], "type": "Regression"}
        row.update(res["metrics"])
        table.append(row)

    for key, res in ensemble_results.items():
        row = {"model": res["name"], "type": "Ensemble"}
        row.update(res["metrics"])
        table.append(row)

    # Sort by test R² descending
    table.sort(key=lambda x: x["test_r2"], reverse=True)
    return table


def build_overfitting_analysis(comparison_table):
    """
    Build overfitting analysis cards for each model.

    Returns:
        List of dicts with model name, type, train_r2, test_r2, gap, fit_status.
    """
    return [
        {
            "model": row["model"],
            "type": row["type"],
            "train_r2": row["train_r2"],
            "test_r2": row["test_r2"],
            "gap": row["gap"],
            "fit_status": row["fit_status"],
        }
        for row in comparison_table
    ]


def build_ensemble_vs_base_comparison(regression_results, ensemble_results):
    """
    Compare each ensemble model against the closest base regression model.

    For each ensemble, find the base model with the best Test R² and compute
    improvement in both RMSE and R².

    Returns:
        List of comparison dicts.
    """
    base_models = []
    for key, res in regression_results.items():
        base_models.append({
            "name": res["name"],
            "rmse": res["metrics"]["rmse"],
            "r2": res["metrics"]["test_r2"],
        })

    # Find the single best base model (highest R²)
    best_base = max(base_models, key=lambda x: x["r2"])

    comparisons = []
    for key, res in ensemble_results.items():
        ens_rmse = res["metrics"]["rmse"]
        ens_r2 = res["metrics"]["test_r2"]
        rmse_imp = best_base["rmse"] - ens_rmse
        r2_imp = ens_r2 - best_base["r2"]

        comparisons.append({
            "ensemble_model": res["name"],
            "best_base_model": best_base["name"],
            "base_rmse": best_base["rmse"],
            "ensemble_rmse": ens_rmse,
            "rmse_improvement": round(rmse_imp, 4),
            "base_r2": best_base["r2"],
            "ensemble_r2": ens_r2,
            "r2_improvement": round(r2_imp, 6),
            "improved": ens_r2 > best_base["r2"],
        })

    return comparisons


def generate_recommendation(comparison_table):
    """
    Auto-generate a final model recommendation.

    Logic: pick the model with the highest Test R² AND lowest RMSE.
    Generate a 3-sentence explanation paragraph.

    Returns:
        Dict with best_model, reason, metrics, second_best.
    """
    # Sort by test_r2 desc, then rmse asc
    sorted_models = sorted(
        comparison_table,
        key=lambda x: (-x["test_r2"], x["rmse"]),
    )

    best = sorted_models[0]
    second = sorted_models[1] if len(sorted_models) > 1 else None

    reason = (
        f"The {best['model']} model achieved the highest Test R² score of "
        f"{best['test_r2']:.4f} with an RMSE of ₹{best['rmse']:.2f}, "
        f"indicating the strongest predictive accuracy among all tested models. "
        f"With a train-test R² gap of {best['gap']:.4f}, the model is classified as "
        f"'{best['fit_status']}', demonstrating reliable generalisation to unseen data. "
    )

    if second:
        reason += (
            f"The second-best model was {second['model']} with a Test R² of "
            f"{second['test_r2']:.4f} and RMSE of ₹{second['rmse']:.2f}."
        )

    result = {
        "best_model": best["model"],
        "reason": reason,
        "metrics": {
            "test_r2": best["test_r2"],
            "rmse": best["rmse"],
            "mae": best["mae"],
            "fit_status": best["fit_status"],
        },
    }

    if second:
        result["second_best"] = second["model"]

    return result
