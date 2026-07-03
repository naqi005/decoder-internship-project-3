"""
Data ingestion & normalization pipeline.

RAW_TICKS (TradingView) -> AGGREGATION (daily OHLCV) -> CLEANING (ffill) -> FEATURE_ENG (indicators.py)

Standard for missing data in this project is forward-fill (ffill) only.
Row deletion and linear interpolation are prohibited (breaks time-series
continuity / fabricates synthetic prices). Backward-fill is prohibited
(introduces look-ahead bias).
"""

import logging
import os

import pandas as pd
from tvDatafeed import TvDatafeed

from . import config

logger = logging.getLogger(__name__)


def fetch_historical(symbol: str = config.SYMBOL, exchange: str = config.EXCHANGE,
                      n_bars: int = config.HISTORY_BARS, use_cache: bool = True) -> pd.DataFrame:
    """Fetch daily OHLCV history from TradingView, with a local CSV cache fallback."""
    cache_path = os.path.join(config.DATA_CACHE_DIR, f"{exchange}_{symbol}_daily.csv")

    if use_cache and os.path.exists(cache_path):
        cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        if len(cached) >= n_bars:
            logger.info("Loaded %d cached bars from %s", len(cached), cache_path)
            return clean_ohlcv(cached)

    tv = TvDatafeed()
    raw = tv.get_hist(symbol=symbol, exchange=exchange, interval=config.TV_INTERVAL, n_bars=n_bars)
    if raw is None or raw.empty:
        raise RuntimeError(f"tvDatafeed returned no data for {exchange}:{symbol}")

    raw = raw[["open", "high", "low", "close", "volume"]].copy()
    raw.index.name = "datetime"

    os.makedirs(config.DATA_CACHE_DIR, exist_ok=True)
    raw.to_csv(cache_path)
    logger.info("Fetched %d bars for %s:%s, cached to %s", len(raw), exchange, symbol, cache_path)

    return clean_ohlcv(raw)


def clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize the time-series index to a continuous daily calendar and
    forward-fill any gaps (market halts, API glitches, missing bars).

    Forward-filled rows carry the last known OHLC forward (as flat candles,
    zero volume) rather than being dropped or interpolated.
    """
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]

    full_index = pd.date_range(start=df.index.min(), end=df.index.max(), freq="D")
    df = df.reindex(full_index)
    df.index.name = "datetime"

    was_missing = df["close"].isna()

    df["close"] = df["close"].ffill()
    df["open"] = df["open"].fillna(df["close"])
    df["high"] = df["high"].fillna(df["close"])
    df["low"] = df["low"].fillna(df["close"])
    df["volume"] = df["volume"].fillna(0.0)

    df["was_ffilled"] = was_missing

    if df[["open", "high", "low", "close"]].isna().any().any():
        raise ValueError("Unfillable leading NaNs remain after ffill (gap at series start)")

    return df