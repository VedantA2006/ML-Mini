"""
feature_engineering.py
======================
Engineers predictive features from raw OHLCV data, defines the target variable,
performs a strict time-based train/test split, and applies StandardScaler.
"""

import numpy as np                             # Numerical operations
import pandas as pd                            # DataFrame operations
from sklearn.preprocessing import StandardScaler  # Feature scaling
from config import (                           # Project-wide settings
    LAG_PERIODS,
    ROLLING_MEAN_WINDOWS,
    ROLLING_STD_WINDOWS,
    RSI_PERIOD,
    MACD_FAST,
    MACD_SLOW,
    MACD_SIGNAL,
    TRAIN_RATIO,
)


def compute_rsi(series: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    """
    Compute the Relative Strength Index (RSI) for a price series.

    Args:
        series: Pandas Series of closing prices.
        period: Look-back window (default 14).

    Returns:
        Pandas Series of RSI values (0–100 scale).
    """
    delta = series.diff()                      # Day-over-day price change
    gain = delta.clip(lower=0)                 # Keep only positive changes (gains)
    loss = -delta.clip(upper=0)                # Keep only negative changes (losses, made positive)

    avg_gain = gain.rolling(window=period, min_periods=period).mean()  # SMA of gains
    avg_loss = loss.rolling(window=period, min_periods=period).mean()  # SMA of losses

    rs = avg_gain / avg_loss                   # Relative strength ratio
    rsi = 100 - (100 / (1 + rs))              # RSI formula
    return rsi


def compute_macd(
    series: pd.Series,
    fast: int = MACD_FAST,
    slow: int = MACD_SLOW,
    signal: int = MACD_SIGNAL,
) -> tuple:
    """
    Compute MACD line and its signal line.

    Args:
        series: Pandas Series of closing prices.
        fast:   Fast EMA period (default 12).
        slow:   Slow EMA period (default 26).
        signal: Signal line EMA period (default 9).

    Returns:
        Tuple of (macd_line, signal_line) as Pandas Series.
    """
    ema_fast = series.ewm(span=fast, adjust=False).mean()    # 12-day EMA
    ema_slow = series.ewm(span=slow, adjust=False).mean()    # 26-day EMA
    macd_line = ema_fast - ema_slow                           # MACD = fast EMA - slow EMA
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()  # 9-day EMA of MACD
    return macd_line, signal_line


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer all predictive features from raw OHLCV data.

    Creates 13 features:
        - Close_lag_1, Close_lag_2, Close_lag_5  (lag features)
        - Rolling_Mean_5, Rolling_Mean_20        (rolling means)
        - Rolling_Std_5                          (rolling std dev)
        - RSI_14                                 (Relative Strength Index)
        - MACD, MACD_Signal                      (trend indicators)
        - Volume_Change_Pct                      (volume momentum)
    Plus the target:
        - Next_Close                             (next day's closing price)

    Args:
        df: Raw OHLCV DataFrame with 'Close' and 'Volume' columns.

    Returns:
        DataFrame with all features and target. NaN rows dropped.
    """
    df = df.copy()                             # Avoid mutating the original DataFrame

    # ── Lag Features ──────────────────────────────────────────────────
    for lag in LAG_PERIODS:                    # [1, 2, 5]
        df[f"Close_lag_{lag}"] = df["Close"].shift(lag)  # Shift close by N days

    # ── Rolling Statistics ────────────────────────────────────────────
    for window in ROLLING_MEAN_WINDOWS:        # [5, 20]
        df[f"Rolling_Mean_{window}"] = (
            df["Close"].rolling(window=window).mean()    # N-day simple moving average
        )

    for window in ROLLING_STD_WINDOWS:         # [5]
        df[f"Rolling_Std_{window}"] = (
            df["Close"].rolling(window=window).std()     # N-day rolling standard deviation
        )

    # ── Technical Indicators ──────────────────────────────────────────
    df["RSI_14"] = compute_rsi(df["Close"])    # 14-day RSI
    df["MACD"], df["MACD_Signal"] = compute_macd(df["Close"])  # MACD + signal

    # ── Volume Feature ────────────────────────────────────────────────
    df["Volume_Change_Pct"] = df["Volume"].pct_change() * 100  # % change in volume

    # ── Target Variable ───────────────────────────────────────────────
    df["Next_Close"] = df["Close"].shift(-1)   # Next day's close (what we predict)

    # ── Drop NaN and Inf rows produced by lags, rolling windows, pct_change, and target shift ──
    df.replace([np.inf, -np.inf], np.nan, inplace=True)  # Convert inf to NaN
    df = df.dropna()                           # Remove incomplete/inf rows

    print(f"[FeatureEng] Engineered features: {df.shape[1]} columns, {df.shape[0]} rows")
    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """
    Return the list of feature column names (excludes target and raw OHLCV).

    Args:
        df: The engineered DataFrame.

    Returns:
        List of feature column name strings.
    """
    # Columns to exclude from model input
    exclude = {"Open", "High", "Low", "Close", "Volume", "Next_Close"}
    features = [col for col in df.columns if col not in exclude]  # Keep engineered only
    return features


def prepare_data(df: pd.DataFrame) -> dict:
    """
    Perform time-based train/test split and StandardScaler transformation.

    Steps:
        1. Extract feature columns and target column.
        2. Split at TRAIN_RATIO boundary (time-based, no shuffle).
        3. Fit StandardScaler on training features only.
        4. Transform both train and test features.
        5. Store scaler, dates, and raw target values for inverse transform.

    Args:
        df: The engineered DataFrame with all features and Next_Close target.

    Returns:
        Dictionary containing:
            X_train, X_test:             Scaled feature arrays (numpy)
            y_train, y_test:             Target arrays (scaled)
            y_train_raw, y_test_raw:     Target arrays (original price scale)
            train_dates, test_dates:     Date strings for chart x-axis
            feature_names:               List of feature names
            scaler_X:                    Fitted StandardScaler for features
            scaler_y:                    Fitted StandardScaler for target
            actual_close_test:           Original Close prices for test period
            dataset_info:                Summary statistics dict
    """
    feature_cols = get_feature_columns(df)     # Get engineered feature names
    target_col = "Next_Close"                  # Prediction target

    X = df[feature_cols].values                # Feature matrix (2D numpy array)
    y = df[target_col].values.reshape(-1, 1)   # Target vector (2D for scaler)

    # ── Time-based split — NEVER shuffle time series data ─────────────
    split_idx = int(len(X) * TRAIN_RATIO)      # Index at 80% mark

    X_train_raw = X[:split_idx]                # First 80% features
    X_test_raw = X[split_idx:]                 # Last 20% features
    y_train_raw = y[:split_idx]                # First 80% target
    y_test_raw = y[split_idx:]                 # Last 20% target

    # ── Extract dates for chart x-axis ────────────────────────────────
    all_dates = df.index.strftime("%Y-%m-%d").tolist()  # Convert to string list
    train_dates = all_dates[:split_idx]        # Dates for training period
    test_dates = all_dates[split_idx:]         # Dates for test period

    # ── Fit StandardScaler on TRAINING data only ──────────────────────
    scaler_X = StandardScaler()                # Scaler for features
    X_train = scaler_X.fit_transform(X_train_raw)   # Fit + transform train features
    X_test = scaler_X.transform(X_test_raw)         # Transform test (no fitting!)

    scaler_y = StandardScaler()                # Separate scaler for target
    y_train = scaler_y.fit_transform(y_train_raw)   # Fit + transform train target
    y_test = scaler_y.transform(y_test_raw)         # Transform test target (no fitting!)

    # ── Store actual close prices for test period (for charts) ────────
    actual_close_test = df["Close"].values[split_idx:].tolist()  # Original close prices

    # ── Dataset summary info ──────────────────────────────────────────
    dataset_info = {
        "total_rows": len(df),                 # Total rows after feature engineering
        "features": len(feature_cols),         # Number of input features
        "train_size": len(X_train),            # Training samples count
        "test_size": len(X_test),              # Testing samples count
        "date_range": {
            "start": all_dates[0],             # First date in dataset
            "end": all_dates[-1],              # Last date in dataset
        },
        "split_date": all_dates[split_idx],    # Date where split occurs
    }

    print(f"[FeatureEng] Train: {len(X_train)} samples, Test: {len(X_test)} samples")
    print(f"[FeatureEng] Split at index {split_idx} ({all_dates[split_idx]})")

    return {
        "X_train": X_train,                   # Scaled training features
        "X_test": X_test,                      # Scaled testing features
        "y_train": y_train.ravel(),            # Scaled training target (1D)
        "y_test": y_test.ravel(),              # Scaled testing target (1D)
        "y_train_raw": y_train_raw.ravel(),    # Original training target prices
        "y_test_raw": y_test_raw.ravel(),      # Original testing target prices
        "train_dates": train_dates,            # Training period date strings
        "test_dates": test_dates,              # Testing period date strings
        "feature_names": feature_cols,         # Feature name list
        "scaler_X": scaler_X,                  # Fitted feature scaler
        "scaler_y": scaler_y,                  # Fitted target scaler
        "actual_close_test": actual_close_test,  # Raw close prices in test set
        "dataset_info": dataset_info,          # Summary statistics
    }


def inverse_transform_predictions(scaler_y, predictions: np.ndarray) -> list:
    """
    Convert scaled predictions back to original price scale.

    Args:
        scaler_y:    The StandardScaler fitted on the target variable.
        predictions: Numpy array of scaled predictions.

    Returns:
        List of float prices in original scale.
    """
    # Reshape to 2D for scaler, inverse transform, then flatten to list
    original = scaler_y.inverse_transform(predictions.reshape(-1, 1))
    return original.ravel().tolist()            # Return as Python list of floats


def get_feature_descriptions() -> list:
    """
    Return a list of dicts describing each engineered feature for the UI.

    Returns:
        List of {name, type, description} dicts.
    """
    return [
        {"name": "Close_lag_1", "type": "Lag", "description": "Previous day closing price"},
        {"name": "Close_lag_2", "type": "Lag", "description": "Closing price 2 days ago"},
        {"name": "Close_lag_5", "type": "Lag", "description": "Closing price 5 days ago"},
        {"name": "Rolling_Mean_5", "type": "Rolling", "description": "5-day rolling mean of Close"},
        {"name": "Rolling_Mean_20", "type": "Rolling", "description": "20-day rolling mean of Close"},
        {"name": "Rolling_Std_5", "type": "Rolling", "description": "5-day rolling standard deviation of Close"},
        {"name": "RSI_14", "type": "Technical", "description": "14-day Relative Strength Index (0-100)"},
        {"name": "MACD", "type": "Technical", "description": "12-day EMA minus 26-day EMA"},
        {"name": "MACD_Signal", "type": "Technical", "description": "9-day EMA of MACD line"},
        {"name": "Volume_Change_Pct", "type": "Volume", "description": "Day-over-day percentage change in volume"},
        {"name": "Next_Close", "type": "Target", "description": "Next day closing price (prediction target)"},
    ]
