"""
data_fetcher.py
===============
Fetches historical OHLCV stock data from Yahoo Finance using the yfinance library.
Supports configurable ticker symbols and date ranges.
"""

import yfinance as yf                          # Yahoo Finance API wrapper
import pandas as pd                            # DataFrame operations
from datetime import datetime, timedelta       # Date arithmetic
from config import (                           # Project-wide defaults
    DEFAULT_TICKER,
    DEFAULT_PERIOD_YEARS,
    DATE_FORMAT,
)


def fetch_stock_data(
    ticker: str = DEFAULT_TICKER,
    start_date: str = None,
    end_date: str = None,
) -> pd.DataFrame:
    """
    Fetch historical OHLCV data for a given ticker from Yahoo Finance.

    Args:
        ticker:     Stock ticker symbol (e.g. 'RELIANCE.NS').
        start_date: Start date string in YYYY-MM-DD format. Defaults to
                    DEFAULT_PERIOD_YEARS years ago from today.
        end_date:   End date string in YYYY-MM-DD format. Defaults to today.

    Returns:
        pd.DataFrame with columns: Date, Open, High, Low, Close, Volume.
        The Date column is set as the index.

    Raises:
        ValueError: If the fetched data is empty (bad ticker / no data).
        ConnectionError: If yfinance cannot reach Yahoo Finance.
    """

    # ── Default date range: last N years ──────────────────────────────
    if end_date is None:                       # No end date → use today
        end_date = datetime.today().strftime(DATE_FORMAT)

    if start_date is None:                     # No start date → N years back
        start_dt = datetime.today() - timedelta(days=DEFAULT_PERIOD_YEARS * 365)
        start_date = start_dt.strftime(DATE_FORMAT)

    print(f"[DataFetcher] Fetching {ticker} from {start_date} to {end_date} ...")

    try:
        # ── Download OHLCV data via yfinance ──────────────────────────
        df = yf.download(
            tickers=ticker,                    # Ticker symbol
            start=start_date,                  # Inclusive start
            end=end_date,                      # Exclusive end
            progress=False,                    # Suppress download bar
            auto_adjust=True,                  # Use adjusted prices
        )
    except Exception as exc:
        # ── Network / API failure ─────────────────────────────────────
        raise ConnectionError(
            f"Failed to fetch data for '{ticker}'. "
            f"Check your internet connection or ticker symbol. Error: {exc}"
        )

    # ── Validate that we actually received data ───────────────────────
    if df is None or df.empty:
        raise ValueError(
            f"No data returned for ticker '{ticker}' between "
            f"{start_date} and {end_date}. "
            f"Please check the ticker symbol and date range."
        )

    # ── Flatten MultiIndex columns if present (yfinance quirk) ────────
    if isinstance(df.columns, pd.MultiIndex):  # e.g. ('Close', 'RELIANCE.NS')
        df.columns = df.columns.get_level_values(0)

    # ── Keep only OHLCV columns and sort by date ascending ────────────
    expected_cols = ["Open", "High", "Low", "Close", "Volume"]
    df = df[[c for c in expected_cols if c in df.columns]]  # Keep available cols
    df = df.sort_index()                       # Ensure chronological order

    print(f"[DataFetcher] Fetched {len(df)} rows for {ticker}")
    return df


def get_data_summary(df: pd.DataFrame, ticker: str) -> dict:
    """
    Generate a summary dictionary of the fetched dataset.

    Args:
        df:     The raw OHLCV DataFrame.
        ticker: The ticker symbol string.

    Returns:
        dict with keys: ticker, rows, columns, date_range, features.
    """
    summary = {
        "ticker": ticker,                      # Stock symbol
        "rows": len(df),                       # Number of trading days
        "columns": list(df.columns),           # Column names
        "date_range": {
            "start": str(df.index.min().date()),   # First date
            "end": str(df.index.max().date()),     # Last date
        },
    }
    return summary
