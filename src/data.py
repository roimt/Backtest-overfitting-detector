"""Stage 1: get daily prices.

We download prices once with yfinance and save them to a CSV file.
Later runs read the CSV, so every run uses exactly the same data
(the internet data can change a little over time).
"""

from pathlib import Path

import pandas as pd
import yfinance as yf

# Fixed dates make the project reproducible.
# Note: in yfinance, "end" is NOT included.
DEFAULT_TICKER = "SPY"
DEFAULT_START = "2016-12-01"
DEFAULT_END = "2026-12-01"
DEFAULT_PATH = Path("data/spy.csv")


def download_prices(ticker=DEFAULT_TICKER, start=DEFAULT_START, end=DEFAULT_END):
    """Download daily close prices from Yahoo Finance.

    Returns a pandas Series with a date index, named "Close".
    The prices are adjusted for dividends and splits (auto_adjust=True),
    so the returns include dividends.
    """
    df = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)
    if df.empty:
        raise RuntimeError(f"No data downloaded for {ticker}. Check your internet.")

    close = df["Close"].copy()
    # yfinance gives times with a time zone (New York). We only need the date.
    close.index = close.index.tz_localize(None).normalize()
    close.index.name = "Date"
    close.name = "Close"
    return close


def save_prices(prices, path=DEFAULT_PATH):
    """Save prices to a CSV file (creates the folder if needed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(path)


def load_prices(path=DEFAULT_PATH):
    """Load prices from a CSV file saved by save_prices()."""
    df = pd.read_csv(path, index_col="Date", parse_dates=True)
    return df["Close"]


def check_prices(prices):
    """Simple checks: the data must be clean before we backtest."""
    if prices.isna().any():
        raise ValueError("Prices contain missing values (NaN).")
    if (prices <= 0).any():
        raise ValueError("Prices must be positive.")
    if not prices.index.is_monotonic_increasing:
        raise ValueError("Dates must be sorted from old to new.")
    if prices.index.has_duplicates:
        raise ValueError("Dates must be unique.")


def get_prices(path=DEFAULT_PATH, ticker=DEFAULT_TICKER, refresh=False):
    """Main function: read the CSV if it exists, otherwise download it.

    Use refresh=True to download again and overwrite the CSV.
    """
    path = Path(path)
    if path.exists() and not refresh:
        prices = load_prices(path)
    else:
        prices = download_prices(ticker)
        save_prices(prices, path)
    check_prices(prices)
    return prices


def to_returns(prices):
    """Daily simple returns: r[t] = price[t] / price[t-1] - 1.

    The first day has no previous price, so we drop it.
    """
    return prices.pct_change().dropna()
