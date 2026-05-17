"""
config.py
=========
Central configuration for the Stock Market Trend Prediction project.
All tunable hyperparameters, default values, and model settings live here.
No hardcoded values should appear in any other module.
"""

# ──────────────────────────── Data Settings ────────────────────────────
DEFAULT_TICKER = "RELIANCE.NS"                # Default stock ticker (NSE)
DEFAULT_PERIOD_YEARS = 3                       # How many years of history to fetch
DATE_FORMAT = "%Y-%m-%d"                       # Standard date format string

# ──────────────────────────── Feature Engineering ──────────────────────
LAG_PERIODS = [1, 2, 5]                        # Lag feature periods (days)
ROLLING_MEAN_WINDOWS = [5, 20]                 # Windows for rolling mean
ROLLING_STD_WINDOWS = [5]                      # Windows for rolling std dev
RSI_PERIOD = 14                                # RSI look-back period
MACD_FAST = 12                                 # MACD fast EMA period
MACD_SLOW = 26                                 # MACD slow EMA period
MACD_SIGNAL = 9                                # MACD signal line EMA period

# ──────────────────────────── Train/Test Split ─────────────────────────
TRAIN_RATIO = 0.80                             # 80% train, 20% test (time-based)

# ──────────────────────────── Regression Model Params ──────────────────
RIDGE_ALPHA = 1.0                              # Ridge regularisation strength
LASSO_ALPHA = 0.01                             # Lasso regularisation strength
POLY_DEGREE = 2                                # Polynomial features degree
SVR_KERNEL = "rbf"                             # SVR kernel type
SVR_C = 100                                    # SVR regularisation parameter
SVR_GAMMA = 0.1                                # SVR kernel coefficient
SVR_EPSILON = 0.1                              # SVR epsilon-tube width

# ──────────────────────────── Ensemble Model Params ────────────────────
RF_N_ESTIMATORS = 100                          # Random Forest tree count
RF_MAX_DEPTH = 10                              # Random Forest max tree depth
RF_RANDOM_STATE = 42                           # Reproducibility seed

XGB_N_ESTIMATORS = 100                         # XGBoost boosting rounds
XGB_LEARNING_RATE = 0.1                        # XGBoost step size
XGB_MAX_DEPTH = 6                              # XGBoost max tree depth
XGB_RANDOM_STATE = 42                          # Reproducibility seed

GB_N_ESTIMATORS = 100                          # Gradient Boosting rounds
GB_LEARNING_RATE = 0.1                         # Gradient Boosting step size
GB_MAX_DEPTH = 4                               # Gradient Boosting max depth
GB_RANDOM_STATE = 42                           # Reproducibility seed

ADA_N_ESTIMATORS = 100                         # AdaBoost rounds
ADA_LEARNING_RATE = 0.1                        # AdaBoost step size
ADA_RANDOM_STATE = 42                          # Reproducibility seed
ADA_BASE_MAX_DEPTH = 3                         # AdaBoost base estimator depth

# ──────────────────────────── Evaluation Thresholds ────────────────────
OVERFIT_GAP_THRESHOLD = 0.15                   # Gap above this → "Overfitting"
UNDERFIT_R2_THRESHOLD = 0.40                   # Test R² below this → "Underfitting"

# ──────────────────────────── Server Settings ──────────────────────────
API_HOST = "0.0.0.0"                           # Bind host
API_PORT = 8000                                # Bind port
CORS_ORIGINS = ["http://localhost:5173",        # Vite dev server
                "http://127.0.0.1:5173"]

# ──────────────────────────── Ticker Options (frontend dropdown) ──────
AVAILABLE_TICKERS = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "WIPRO.NS",
    "HDFCBANK.NS",
]
