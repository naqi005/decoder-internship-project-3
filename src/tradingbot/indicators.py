"""Mathematical evaluation of market state (Process stage of the IPO framework)."""

import pandas as pd


def add_moving_averages(df: pd.DataFrame, fast_period: int, slow_period: int) -> pd.DataFrame:
    """Attach fast/slow simple moving averages of the close price."""
    out = df.copy()
    out["fast_ma"] = out["close"].rolling(window=fast_period, min_periods=fast_period).mean()
    out["slow_ma"] = out["close"].rolling(window=slow_period, min_periods=slow_period).mean()
    return out