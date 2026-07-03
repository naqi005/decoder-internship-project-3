import numpy as np
import pandas as pd
import pytest

from tradingbot.backtest import run_backtest


def _synthetic_df(closes):
    idx = pd.date_range("2024-01-01", periods=len(closes), freq="D")
    closes = np.array(closes, dtype=float)
    return pd.DataFrame({
        "open": closes, "high": closes * 1.001, "low": closes * 0.999,
        "close": closes, "volume": np.ones_like(closes),
    }, index=idx)


def test_no_lookahead_flat_when_never_crosses():
    # Slow MA period longer than data -> always NaN -> never enters -> flat equity.
    closes = [100 + i for i in range(20)]
    df = _synthetic_df(closes)
    result = run_backtest(df, fast_period=3, slow_period=50, sl_pct=0.02, tp_pct=0.06,
                           initial_capital=1000)
    assert (result.df["stance"] == 0).all()
    assert result.df["equity_curve"].iloc[-1] == pytest.approx(1000)
    assert result.trades == []


def test_entry_return_excluded_on_entry_day():
    # Construct data where fast crosses above slow only once, confirm the very
    # entry-day bar contributes zero strategy return (shift(1) guard).
    closes = [100] * 5 + [90, 80, 70, 60, 200]  # sharp dip then spike triggers crossover late
    df = _synthetic_df(closes)
    result = run_backtest(df, fast_period=2, slow_period=4, sl_pct=0.5, tp_pct=0.5,
                           initial_capital=1000)
    entry_rows = result.df[result.df["stance"].diff() == 1]
    if not entry_rows.empty:
        entry_date = entry_rows.index[0]
        # Strategy return on the entry bar itself must be 0 (stance.shift(1) was 0 going in)
        assert result.df.loc[entry_date, "strategy_log_return"] == pytest.approx(0.0)


def test_equity_never_negative_or_nan():
    closes = list(np.linspace(100, 50, 30)) + list(np.linspace(50, 150, 30))
    df = _synthetic_df(closes)
    result = run_backtest(df, fast_period=5, slow_period=15, sl_pct=0.02, tp_pct=0.06,
                           initial_capital=1000)
    assert not result.df["equity_curve"].isna().any()
    assert (result.df["equity_curve"] > 0).all()