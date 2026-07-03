"""
Simulating execution across historical market data (the Output stage of the
IPO framework).

    Strategy_Log_Returns = ln(exec_price[t] / exec_price[t-1]) * Stance.shift(1)
    Equity_Curve          = Initial_Capital * exp(Strategy_Log_Returns.cumsum())

`Stance.shift(1)` is the load-bearing detail: a position decided using bar
t's data can only earn the return realized *after* bar t, never during it.
Omitting the shift would let the backtest "trade on the candle it just saw
close" -- the textbook look-ahead bias bug.

`exec_price` is the close price on every bar, except on a trade's exit bar,
where it is replaced by the actual take-profit/stop-loss fill price. This
keeps the vectorized return series faithful to the discrete intrabar fills
produced by the strategy engine (see strategy.py) instead of assuming every
exit happens to land exactly on the daily close.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config, indicators, metrics, strategy


@dataclass
class BacktestResult:
    df: pd.DataFrame            # full frame with indicators, stance, returns, equity
    trades: list
    kpis: dict


def _build_exec_price(df: pd.DataFrame, trades: list) -> pd.Series:
    exec_price = df["close"].copy()
    for tr in trades:
        exec_price.loc[tr.exit_date] = tr.exit_price
    return exec_price


def run_backtest_on_indicators(df: pd.DataFrame, fast_period: int = config.FAST_MA_PERIOD,
                                slow_period: int = config.SLOW_MA_PERIOD,
                                sl_pct: float = config.STOP_LOSS_PCT,
                                tp_pct: float = config.TAKE_PROFIT_PCT,
                                initial_capital: float = config.INITIAL_CAPITAL) -> BacktestResult:
    """
    Run the signal engine -> equity curve -> KPI pipeline on a frame that
    *already* has fast_ma/slow_ma columns.

    Used directly by wfo.py, whose cycles are slices of a dataset that had
    indicators computed once over the full history (so each cycle keeps its
    true warm-up lookback instead of recomputing MAs from a truncated slice).
    """
    work = df.copy()
    stance, trades = strategy.run_signal_engine(work, fast_period, slow_period, sl_pct, tp_pct)
    work["stance"] = stance

    exec_price = _build_exec_price(work, trades)
    log_returns = np.log(exec_price / exec_price.shift(1))

    # The look-ahead-bias guard: today's exposure was decided using yesterday's stance.
    # fillna(0) handles the very first bar, which has no prior price to derive a return from.
    work["strategy_log_return"] = (log_returns * work["stance"].shift(1).fillna(0)).fillna(0)
    work["strategy_return"] = np.expm1(work["strategy_log_return"])

    work["equity_curve"] = initial_capital * np.exp(work["strategy_log_return"].cumsum())

    kpis = metrics.summarize(work["equity_curve"], work["strategy_return"], trades)

    return BacktestResult(df=work, trades=trades, kpis=kpis)


def run_backtest(df: pd.DataFrame, fast_period: int = config.FAST_MA_PERIOD,
                  slow_period: int = config.SLOW_MA_PERIOD,
                  sl_pct: float = config.STOP_LOSS_PCT,
                  tp_pct: float = config.TAKE_PROFIT_PCT,
                  initial_capital: float = config.INITIAL_CAPITAL) -> BacktestResult:
    """Convenience wrapper: compute indicators on df, then run the backtest."""
    work = indicators.add_moving_averages(df, fast_period, slow_period)
    return run_backtest_on_indicators(work, fast_period, slow_period, sl_pct, tp_pct, initial_capital)