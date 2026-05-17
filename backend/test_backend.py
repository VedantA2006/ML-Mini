import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_fetcher import fetch_stock_data, get_data_summary
from feature_engineering import engineer_features, prepare_data
from models.regression_models import run_all_regression_models
from models.ensemble_models import run_all_ensemble_models
from evaluator import evaluate_all_models, build_comparison_table, build_ensemble_vs_base_comparison

def run_test():
    print("Testing pipeline...")
    try:
        raw_df = fetch_stock_data("RELIANCE.NS", "2023-01-01", "2024-01-01")
        eng_df = engineer_features(raw_df)
        data = prepare_data(eng_df)
        
        reg_results = run_all_regression_models(
            data["X_train"], data["y_train"],
            data["X_test"], data["y_test"],
            data["scaler_y"], data["feature_names"],
        )
        
        ens_results = run_all_ensemble_models(
            data["X_train"], data["y_train"],
            data["X_test"], data["y_test"],
            data["scaler_y"], data["feature_names"],
        )
        
        reg_results, ens_results = evaluate_all_models(
            reg_results, ens_results,
            data["y_train_raw"], data["y_test_raw"],
        )
        
        comparison_table = build_comparison_table(reg_results, ens_results)
        print("Test complete. Found models:", len(comparison_table))
        print("Success!")
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Error: {e}")

if __name__ == "__main__":
    run_test()
