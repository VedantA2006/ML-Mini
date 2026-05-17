"""
app.py
======
FastAPI application serving the Stock Market Trend Prediction API.
Endpoints:
    POST /api/run          — Run full ML pipeline for a given ticker.
    GET  /api/data-preview — Return last 15 rows of engineered features.
    GET  /api/health       — Health check.
"""

import sys
import os
from datetime import datetime

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import pandas as pd

# ── Add project root to path so modules import correctly ─────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import API_HOST, API_PORT, CORS_ORIGINS, AVAILABLE_TICKERS
from data_fetcher import fetch_stock_data, get_data_summary
from feature_engineering import (
    engineer_features,
    prepare_data,
    get_feature_descriptions,
)
from models.regression_models import run_all_regression_models
from models.ensemble_models import run_all_ensemble_models
from evaluator import (
    evaluate_all_models,
    build_comparison_table,
    build_overfitting_analysis,
    build_ensemble_vs_base_comparison,
    generate_recommendation,
)

# ── FastAPI app instance ──────────────────────────────────────────────
app = FastAPI(
    title="Stock ML Prediction API",
    description="ML-based stock price prediction with 9 models",
    version="1.0.0",
)

# ── CORS middleware so React frontend can call the API ────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory cache for the latest run ────────────────────────────────
_cache = {
    "engineered_df": None,
    "last_results": None,
}


from typing import Optional

# ── Request / Response models ─────────────────────────────────────────
class RunRequest(BaseModel):
    """Request body for POST /api/run."""
    ticker: str = "RELIANCE.NS"
    start_date: Optional[str] = None
    end_date: Optional[str] = None


# ══════════════════════════════════════════════════════════════════════
# ENDPOINTS
# ══════════════════════════════════════════════════════════════════════

@app.get("/api/health")
def health_check():
    """Health check endpoint."""
    return {"status": "ok", "timestamp": datetime.now().isoformat()}


@app.get("/api/data-preview")
def data_preview():
    """Return last 15 rows of the engineered feature dataset."""
    try:
        if _cache["engineered_df"] is None:
            raise HTTPException(
                status_code=400,
                detail="No data available. Please run analysis first.",
            )
        df = _cache["engineered_df"]
        preview = df.tail(15).copy()
        preview.index = preview.index.strftime("%Y-%m-%d")
        preview = preview.reset_index() # Include date as a column
        return {"data": preview.to_dict(orient="records"), "columns": list(preview.columns)}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/tickers")
def get_tickers():
    """Return available ticker options."""
    return {"tickers": AVAILABLE_TICKERS}


@app.post("/api/run")
def run_analysis(request: RunRequest):
    """
    Run the full ML pipeline: fetch data, engineer features, train 9 models,
    evaluate, compare, and return all results.
    """
    try:
        ticker = request.ticker
        start_date = request.start_date
        end_date = request.end_date

        # ── Step 1: Fetch stock data ──────────────────────────────────
        print(f"\n{'='*60}")
        print(f"[API] Starting analysis for {ticker}")
        print(f"{'='*60}")
        raw_df = fetch_stock_data(ticker, start_date, end_date)
        data_summary = get_data_summary(raw_df, ticker)

        # ── Step 2: Engineer features ─────────────────────────────────
        eng_df = engineer_features(raw_df)
        _cache["engineered_df"] = eng_df

        # ── Step 3: Prepare train/test split ──────────────────────────
        data = prepare_data(eng_df)

        # ── Step 4: Train regression models ───────────────────────────
        reg_results = run_all_regression_models(
            data["X_train"], data["y_train"],
            data["X_test"], data["y_test"],
            data["scaler_y"], data["feature_names"],
        )

        # ── Step 5: Train ensemble models ─────────────────────────────
        ens_results = run_all_ensemble_models(
            data["X_train"], data["y_train"],
            data["X_test"], data["y_test"],
            data["scaler_y"], data["feature_names"],
        )

        # ── Step 6: Evaluate all models ───────────────────────────────
        reg_results, ens_results = evaluate_all_models(
            reg_results, ens_results,
            data["y_train_raw"], data["y_test_raw"],
        )

        # ── Step 7: Build comparison & analysis ───────────────────────
        comparison_table = build_comparison_table(reg_results, ens_results)
        overfitting_analysis = build_overfitting_analysis(comparison_table)
        ensemble_comparison = build_ensemble_vs_base_comparison(reg_results, ens_results)
        recommendation = generate_recommendation(comparison_table)

        print(f"\n[API] ✅ Analysis complete! Best model: {recommendation['best_model']}")

        # ── Build response ────────────────────────────────────────────
        def _serialize_results(results, include_importances=False):
            """Convert model results to JSON-serialisable format."""
            out = {}
            for key, res in results.items():
                entry = {
                    "name": res["name"],
                    "train_pred": res["train_pred"],
                    "test_pred": res["test_pred"],
                    "metrics": res["metrics"],
                    "train_time_ms": res["train_time_ms"],
                }
                if include_importances and "feature_importances" in res:
                    entry["feature_importances"] = res["feature_importances"]
                if "coefficients" in res:
                    entry["coefficients"] = res["coefficients"]
                if "selected_features" in res:
                    entry["selected_features"] = res["selected_features"]
                out[key] = entry
            return out

        response = {
            "dataset_info": {
                **data["dataset_info"],
                "ticker": ticker,
                "feature_descriptions": get_feature_descriptions(),
            },
            "dates": {
                "train": data["train_dates"],
                "test": data["test_dates"],
            },
            "actual_prices": {
                "train": data["y_train_raw"].tolist(),
                "test": data["y_test_raw"].tolist(),
            },
            "regression_results": _serialize_results(reg_results),
            "ensemble_results": _serialize_results(ens_results, include_importances=True),
            "comparison_table": comparison_table,
            "overfitting_analysis": overfitting_analysis,
            "ensemble_comparison": ensemble_comparison,
            "final_recommendation": recommendation,
        }

        _cache["last_results"] = response
        return response

    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except ConnectionError as ce:
        raise HTTPException(status_code=503, detail=str(ce))
    except Exception as e:
        print(f"[API] ❌ Error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")


# ── Run server ────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"[Server] Starting on http://{API_HOST}:{API_PORT}")
    uvicorn.run(app, host=API_HOST, port=API_PORT)
