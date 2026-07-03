"""
The Execution Skeleton: strict conditional logic matrix for trade entries and exits.

    IF (Fast_MA > Slow_MA) AND (Position == 0):
        -> Execute BUY (Market Entry)
    ELSE IF (Unrealized Profit >= Target_TP):
        -> Execute SELL (Profit Realization)
    ELSE IF (Unrealized Loss >= Max_SL):
        -> Execute SELL (Risk Liquidation)

This is inherently stateful (position/entry price depend on prior bars), so it
is evaluated bar-by-bar rather than fully vectorized. The resulting `stance`
series (0 = flat, 1 = long) is later combined with market returns using
`stance.shift(1)` (see backtest.py) to keep the vectorized P&L calculation
free of look-ahead bias.

Modeling assumption: daily OHLC bars cannot reveal whether the day's high or
low was touched first intraday. When both the take-profit and stop-loss
levels fall within the same bar's [low, high] range, this engine resolves the
collision in favor of the stop-loss. This is the conservative, standard
backtesting convention -- it never overstates the strategy's edge.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Trade:
    entry_date: pd.Timestamp
    entry_price: float
    exit_date: pd.Timestamp
    exit_price: float
    exit_reason: str  # "take_profit" | "stop_loss"
    pnl_pct: float


def run_signal_engine(df: pd.DataFrame, fast_period: int, slow_period: int,
                       sl_pct: float, tp_pct: float) -> tuple[pd.Series, list[Trade]]:
    """
    Evaluate the entry/exit logic matrix bar-by-bar.

    Returns:
        stance: pd.Series indexed like df, 1 while holding a long position
                (from the entry bar through the exit bar inclusive), else 0.
        trades: list of closed Trade records.
    """
    idx = df.index
    fast_ma = df["fast_ma"].to_numpy()
    slow_ma = df["slow_ma"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()

    n = len(df)
    stance = np.zeros(n, dtype=int)
    trades: list[Trade] = []

    position = 0
    entry_price = 0.0
    entry_date = None

    for t in range(n):
        if np.isnan(fast_ma[t]) or np.isnan(slow_ma[t]):
            stance[t] = position
            continue

        if position == 0:
            if fast_ma[t] > slow_ma[t]:
                position = 1
                entry_price = close[t]
                entry_date = idx[t]
        else:
            tp_level = entry_price * (1 + tp_pct)
            sl_level = entry_price * (1 - sl_pct)
            hit_sl = low[t] <= sl_level
            hit_tp = high[t] >= tp_level

            if hit_sl:
                trades.append(Trade(entry_date, entry_price, idx[t], sl_level, "stop_loss",
                                     sl_level / entry_price - 1))
                position = 0
            elif hit_tp:
                trades.append(Trade(entry_date, entry_price, idx[t], tp_level, "take_profit",
                                     tp_level / entry_price - 1))
                position = 0

        stance[t] = position

    return pd.Series(stance, index=idx, name="stance"), trades