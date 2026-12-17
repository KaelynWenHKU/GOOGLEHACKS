"""
data/ingestion/market_data.py
================================
Market data feature computation using yfinance (free, no API key).

Computes the 4 market-derived dimensions of the 8-dim feature vector:
  [0] xlv_ret_5d      — XLV 5-day log return
  [1] xlv_vol_20d     — XLV 20-day rolling volatility
  [2] ibb_spy_ratio   — IBB 20d return minus SPY 20d return (relative strength)
  [3] xlv_rsi_14d     — XLV 14-day RSI, normalised to [0, 1]
  [7] xlv_put_call_ratio — XLV options put/call ratio from CBOE daily data

The remaining 3 features (indices 4, 5, 6) are computed from MongoDB
in hmm/features.py, which assembles the full 8-dim vector.

Cache strategy: downloaded price data is saved as Parquet in data/cache/
keyed by ticker-range, so repeated calls for nearby dates reuse the same file.
"""

import logging
import os
import pickle
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

logger = logging.getLogger(__name__)

# ETF tickers used for feature computation
UNIVERSE_TICKERS = ["XLV", "IBB", "XBI", "SPY"]

# CBOE daily options statistics URL (free, no auth)
CBOE_OPTIONS_URL = "https://www.cboe.com/us/options/market_statistics/daily/"

# Cache directory relative to this file: ../../cache → data/cache/
_CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"


# ---------------------------------------------------------------------------
# Internal cache helpers
# ---------------------------------------------------------------------------

def _get_cache_path(start: str, end: str) -> Path:
    """Return path for a cached price Parquet file covering start→end."""
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # Key on start/end dates so stale ranges don't get reused silently
    filename = f"prices_{start}_{end}.parquet"
    return _CACHE_DIR / filename


def _load_prices(start: str, end: str) -> pd.DataFrame:
    """
    Download UNIVERSE_TICKERS adjusted close prices, with disk caching.

    If a Parquet file for this date range already exists it is returned
    immediately, otherwise yfinance is called and the result is persisted.

    Args:
        start: ISO date string for the download start (inclusive).
        end:   ISO date string for the download end (exclusive).

    Returns:
        DataFrame of adjusted closing prices, columns = tickers, DatetimeIndex.

    Raises:
        ValueError: If the download returns an empty DataFrame.
    """
    cache_path = _get_cache_path(start, end)

    # --- Cache hit ---
    if cache_path.exists():
        logger.debug("Cache hit: %s", cache_path.name)
        print(f"  [cache] Loading prices from {cache_path.name}")
        closes = pd.read_parquet(cache_path)
        return closes

    # --- Cache miss: download via yfinance ---
    print(f"  [download] Fetching {UNIVERSE_TICKERS} from {start} to {end} via yfinance...")
    raw = yf.download(
        UNIVERSE_TICKERS,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
    )

    if raw.empty:
        raise ValueError(f"yfinance returned empty data for {start} → {end}")

    # yfinance returns a MultiIndex (metric, ticker) when multiple tickers are given
    if isinstance(raw.columns, pd.MultiIndex):
        closes = raw["Close"].dropna(how="all")
    else:
        # Single-ticker edge case (shouldn't happen here but guard it)
        closes = raw[["Close"]].rename(columns={"Close": UNIVERSE_TICKERS[0]})

    print(f"  [download] Got {len(closes)} trading days, {closes.shape[1]} tickers.")
    closes.to_parquet(cache_path)
    return closes


# ---------------------------------------------------------------------------
# Feature computation helpers (each takes the full closes DataFrame)
# ---------------------------------------------------------------------------

def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """
    Compute the Relative Strength Index (RSI) for a price series.

    Uses simple rolling means of gains and losses (not Wilder smoothing).
    A fully observed flat window is neutral (50); warm-up stays unavailable.

    Args:
        series: Adjusted closing price series (must be longer than `period`).
        period: Lookback window in trading days (default 14).

    Returns:
        RSI series with values 0–100. Same index as input.
    """
    delta = series.diff()
    # Separate positive and negative price changes
    gain = delta.clip(lower=0).rolling(window=period, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).rolling(window=period, min_periods=period).mean()

    # rs = inf when loss == 0 (pure uptrend) → RSI approaches 100 (correct)
    # numpy handles inf arithmetic: 100 - 100/(1+inf) == 100
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    # Only observed zero-gain, zero-loss windows are neutral. NaN warm-up
    # windows do not match this mask and remain unavailable.
    return rsi.mask((gain == 0) & (loss == 0), 50.0)


def _validated_xlv_window(closes: pd.DataFrame, size: int) -> pd.Series:
    """Reject incomplete observations rather than silently extending a window."""
    if (not isinstance(closes.index, pd.DatetimeIndex)
            or closes.index.hasnans or not closes.index.is_unique
            or not closes.index.is_monotonic_increasing):
        raise ValueError("XLV features require unique, increasing dates")
    if not closes.columns.is_unique or "XLV" not in closes.columns:
        raise ValueError("XLV price column required")
    try:
        window = closes["XLV"].tail(size).astype(float)
    except (TypeError, ValueError):
        raise ValueError("XLV prices must be numeric") from None
    if not np.isfinite(window.to_numpy()).all() or (window <= 0).any():
        raise ValueError("XLV prices must be finite and positive")
    return window


def compute_xlv_ret_5d(closes: pd.DataFrame) -> float:
    """
    Compute the 5-day log return for XLV using the last 6 closing prices.

    Formula: log(P_t / P_{t-5})

    Args:
        closes: DataFrame of adjusted closing prices with ticker columns.

    Returns:
        5-day log return as a float (typically ±0.05 range).
    """
    xlv = _validated_xlv_window(closes, 6)
    if len(xlv) < 6:
        raise ValueError(f"Need ≥6 XLV closes for 5d return, got {len(xlv)}")
    return float(np.log(xlv.iloc[-1] / xlv.iloc[-6]))


def compute_xlv_vol_20d(closes: pd.DataFrame) -> float:
    """
    Compute the 20-day rolling standard deviation of XLV daily log returns.

    This is the raw daily vol (not annualised). Typical range: 0.005 – 0.025.

    Args:
        closes: DataFrame of adjusted closing prices.

    Returns:
        Standard deviation of the last 20 daily log returns (positive float).
    """
    xlv = _validated_xlv_window(closes, 21)
    if len(xlv) < 21:
        raise ValueError(f"Need ≥21 XLV closes for 20d vol, got {len(xlv)}")
    # Compute daily log returns, then take std of last 20
    daily_log_rets = np.log(xlv / xlv.shift(1)).dropna()
    return float(daily_log_rets.iloc[-20:].std())


def compute_ibb_spy_ratio(closes: pd.DataFrame) -> float:
    """
    Compute IBB relative strength vs SPY over 20 trading days.

    Formula: log(IBB_t / IBB_{t-20}) - log(SPY_t / SPY_{t-20})
    Positive = healthcare biotech outperforming broad market.

    Args:
        closes: DataFrame of adjusted closing prices.

    Returns:
        20-day relative log return of IBB over SPY (typically ±0.10 range).
    """
    # Never drop each ticker's missing rows independently: doing so can
    # compare returns measured over different sessions.
    if (not isinstance(closes.index, pd.DatetimeIndex)
            or closes.index.hasnans or not closes.index.is_unique
            or not closes.index.is_monotonic_increasing):
        raise ValueError("Relative returns require unique, increasing dates")
    if not closes.columns.is_unique or not {"IBB", "SPY"}.issubset(closes.columns):
        raise ValueError("Relative returns require IBB and SPY columns")
    window = closes.loc[:, ["IBB", "SPY"]].tail(21)
    try:
        values = window.to_numpy(dtype=float)
    except (TypeError, ValueError):
        raise ValueError("Relative returns require numeric prices") from None
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Relative returns require finite positive prices on matching dates")
    ibb = window["IBB"].astype(float)
    spy = window["SPY"].astype(float)
    if len(ibb) < 21 or len(spy) < 21:
        raise ValueError("Need ≥21 closes for IBB/SPY to compute 20d relative return")
    ibb_ret_20d = float(np.log(ibb.iloc[-1] / ibb.iloc[-21]))
    spy_ret_20d = float(np.log(spy.iloc[-1] / spy.iloc[-21]))
    return ibb_ret_20d - spy_ret_20d


# ---------------------------------------------------------------------------
# Main public API
# ---------------------------------------------------------------------------

def get_market_features(target_date: str) -> dict[str, float]:
    """
    Download price history and compute the 4 market-derived feature values
    for a given date. Uses strictly data available BEFORE/ON that date.

    Args:
        target_date: ISO date string "YYYY-MM-DD". Features are computed
                     as of market close on this date.

    Returns:
        Dict with keys: xlv_ret_5d, xlv_vol_20d, ibb_spy_ratio, xlv_rsi_14d.
        All values are raw (not yet standardised — standardisation happens in hmm/features.py).

    Raises:
        ValueError: If insufficient price history is available for the date.
    """
    # We need ~30 trading days of history; 60 calendar days is a safe buffer
    target_ts = pd.Timestamp(target_date)
    start_ts = target_ts - pd.Timedelta(days=60)
    # yfinance end is exclusive, so add 1 day to include target_date
    end_ts = target_ts + pd.Timedelta(days=1)

    start_str = start_ts.strftime("%Y-%m-%d")
    end_str = end_ts.strftime("%Y-%m-%d")

    print(f"\n[market_data] Computing features for {target_date}")
    closes = _load_prices(start_str, end_str)

    # Validate before filtering: comparisons with NaT are false and would
    # otherwise silently discard records with unknown observation dates.
    if (not isinstance(closes.index, pd.DatetimeIndex)
            or closes.index.hasnans or not closes.index.is_unique
            or not closes.index.is_monotonic_increasing):
        raise ValueError("Market features require unique, increasing dates")

    # Restrict to data on or before target_date (no lookahead)
    closes = closes[closes.index <= target_ts]
    # A successful download can still stop before the requested session.
    # Never relabel the last available observation as today's evidence.
    if target_ts not in closes.index:
        raise ValueError("Market prices unavailable for target date")

    if len(closes) < 22:
        raise ValueError(
            f"Only {len(closes)} trading days available up to {target_date}; "
            "need at least 22 for all features."
        )

    # Compute RSI on full available XLV series, then take the last value
    xlv_rsi_series = compute_rsi(closes["XLV"].dropna(), period=14)
    xlv_rsi_raw = float(xlv_rsi_series.dropna().iloc[-1])
    # Normalise RSI from [0, 100] → [0, 1] as specified in Section 6
    xlv_rsi_norm = xlv_rsi_raw / 100.0

    features = {
        "xlv_ret_5d": compute_xlv_ret_5d(closes),
        "xlv_vol_20d": compute_xlv_vol_20d(closes),
        "ibb_spy_ratio": compute_ibb_spy_ratio(closes),
        "xlv_rsi_14d": xlv_rsi_norm,
    }

    return features


def parse_xlv_put_call(rows: pd.DataFrame, target_date: str) -> float:
    """Validate normalized daily contract volumes and return XLV puts / calls.

    This is a local evidence contract, not a Cboe CSV schema. Acquisition must
    separately establish provenance, exchange coverage and availability time.
    Required named columns are date (ISO session date), symbol, calls and puts.
    Exactly one XLV row for the requested date is required; other rows are ignored.
    """
    try:
        if datetime.strptime(target_date, "%Y-%m-%d").strftime("%Y-%m-%d") != target_date:
            raise ValueError("Noncanonical date")
        required = {"date", "symbol", "calls", "puts"}
        if not rows.columns.is_unique or not required.issubset(rows.columns):
            raise ValueError("Invalid schema")
        selected = rows.loc[(rows["date"] == target_date) & (rows["symbol"] == "XLV")]
        if len(selected) != 1:
            raise ValueError("Exactly one observation required")
        volumes = []
        for name in ("calls", "puts"):
            raw = selected.iloc[0][name]
            if isinstance(raw, (bool, np.bool_)):
                raise ValueError("Boolean volume")
            value = float(raw)
            if not np.isfinite(value) or value < 0 or not value.is_integer():
                raise ValueError("Invalid contract count")
            volumes.append(value)
        calls, puts = volumes
        if calls == 0:
            raise ValueError("Undefined ratio")
        ratio = puts / calls
        if not np.isfinite(ratio):
            raise ValueError("Invalid ratio")
        return ratio
    except Exception:
        # Avoid exposing provider payloads or credentials in error messages.
        raise ValueError("XLV put/call data unavailable") from None


def get_xlv_put_call_ratio(target_date: str) -> float:
    """Withhold the feature until a verified symbol-level source is configured.

    The reviewed Cboe daily summary does not establish the assumed XLV CSV
    schema. Do not infer symbol-level observations from aggregate ETP ratios.
    See docs/options-source-audit.md. Validated local volumes can instead be
    parsed with parse_xlv_put_call; provenance must be audited separately.
    """
    raise ValueError("XLV put/call data unavailable")


def get_features_for_date_range(
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """
    Compute market features for every trading day in a date range.

    Used during historical data seeding (2015–2024) to batch-populate
    the regime_states collection. Efficiently downloads all price data
    in a single yfinance call rather than one call per date.

    Args:
        start_date: ISO date string — first day to compute features for.
        end_date: ISO date string — last day to compute features for.

    Returns:
        DataFrame indexed by date, with columns:
        xlv_ret_5d, xlv_vol_20d, ibb_spy_ratio, xlv_rsi_14d.
    """
    # Add 60-day lead-in so even the first date has full history
    lead_start = (pd.Timestamp(start_date) - pd.Timedelta(days=90)).strftime("%Y-%m-%d")
    end_exclusive = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    print(f"\n[market_data] Batch-computing features from {start_date} to {end_date}")
    all_closes = _load_prices(lead_start, end_exclusive)

    # Get the list of trading days in the requested range
    trading_days = all_closes.index[
        (all_closes.index >= pd.Timestamp(start_date)) &
        (all_closes.index <= pd.Timestamp(end_date))
    ]

    print(f"  [batch] Processing {len(trading_days)} trading days...")
    records: list[dict] = []

    for day in trading_days:
        # Reuse validated arithmetic; never skip malformed rows and silently
        # shorten a historical training dataset. Each window ends on this day.
        history = all_closes.loc[:day]
        ret = compute_xlv_ret_5d(history)
        vol = compute_xlv_vol_20d(history)
        relative = compute_ibb_spy_ratio(history)
        rsi = compute_rsi(_validated_xlv_window(history, 15), period=14).iloc[-1]
        if not np.isfinite(rsi):
            raise ValueError("Insufficient XLV history for RSI")
        records.append({
            "date": day,
            "xlv_ret_5d": ret,
            "xlv_vol_20d": vol,
            "ibb_spy_ratio": relative,
            "xlv_rsi_14d": float(rsi) / 100.0,
        })

    result = pd.DataFrame(records, columns=[
        "date", "xlv_ret_5d", "xlv_vol_20d", "ibb_spy_ratio", "xlv_rsi_14d",
    ]).set_index("date")
    print(f"  [batch] Done. Computed features for {len(result)} trading days.")
    return result


# ---------------------------------------------------------------------------
# Run-as-main: test output for today + validation on 5 dates in 2023
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import random

    logging.basicConfig(level=logging.WARNING)

    print("=" * 60)
    print("HealthQuant — market_data.py self-test")
    print("=" * 60)

    # ---- Test 1: today's date ----
    today = datetime.today().strftime("%Y-%m-%d")
    print(f"\n--- Feature values for TODAY ({today}) ---")
    try:
        today_features = get_market_features(today)
        for k, v in today_features.items():
            print(f"  {k:25s} = {v:.6f}")
    except Exception as e:
        print(f"  ERROR: {e}")

    # ---- Test 2: 5 random dates in 2023 ----
    print("\n--- Validation: 5 random trading dates in 2023 ---")

    # Deterministic seed so results are reproducible
    random.seed(42)
    # Generate random weekdays in 2023 (avoid weekends; market is open ~252 days)
    test_dates: list[str] = []
    while len(test_dates) < 5:
        day_offset = random.randint(0, 364)
        candidate = (datetime(2023, 1, 3) + timedelta(days=day_offset))
        # Skip weekends
        if candidate.weekday() < 5:
            test_dates.append(candidate.strftime("%Y-%m-%d"))

    print(f"\n  Selected dates: {test_dates}\n")

    all_ok = True
    for date_str in test_dates:
        print(f"  Date: {date_str}")
        try:
            feats = get_market_features(date_str)

            # Sanity checks
            ret = feats["xlv_ret_5d"]
            vol = feats["xlv_vol_20d"]
            ratio = feats["ibb_spy_ratio"]
            rsi = feats["xlv_rsi_14d"]

            ret_ok  = -0.20 < ret < 0.20      # 5d returns rarely exceed ±20%
            vol_ok  = vol > 0                   # vol must be positive
            ratio_ok = -0.30 < ratio < 0.30    # relative strength rarely ±30%
            rsi_ok  = 0.0 <= rsi <= 1.0        # normalised to [0, 1]

            status = "✓" if all([ret_ok, vol_ok, ratio_ok, rsi_ok]) else "✗"
            if not all([ret_ok, vol_ok, ratio_ok, rsi_ok]):
                all_ok = False

            print(f"    xlv_ret_5d      = {ret:+.6f}  {'✓' if ret_ok else '✗ OUT OF RANGE'}")
            print(f"    xlv_vol_20d     = {vol:.6f}   {'✓' if vol_ok else '✗ MUST BE POSITIVE'}")
            print(f"    ibb_spy_ratio   = {ratio:+.6f}  {'✓' if ratio_ok else '✗ OUT OF RANGE'}")
            print(f"    xlv_rsi_14d     = {rsi:.6f}   {'✓' if rsi_ok else '✗ MUST BE 0–1'}")
            print(f"    → All checks: {status}\n")

        except Exception as e:
            print(f"    ERROR: {e}\n")
            all_ok = False

    print("=" * 60)
    print(f"Validation result: {'ALL PASSED ✓' if all_ok else 'SOME CHECKS FAILED ✗'}")
    print("=" * 60)
