import pandas as pd

from tradingbot.strategy import run_signal_engine


def _make_df(rows):
    """rows: list of dicts with fast_ma, slow_ma, high, low, close."""
    idx = pd.date_range("2024-01-01", periods=len(rows), freq="D")
    return pd.DataFrame(rows, index=idx)


def test_no_entry_when_fast_below_slow():
    rows = [{"fast_ma": 90, "slow_ma": 100, "high": 101, "low": 99, "close": 100}] * 5
    df = _make_df(rows)
    stance, trades = run_signal_engine(df, 50, 200, sl_pct=0.02, tp_pct=0.06)
    assert (stance == 0).all()
    assert trades == []


def test_entry_on_crossover_then_take_profit_exit():
    rows = [
        {"fast_ma": 90, "slow_ma": 100, "high": 100, "low": 100, "close": 100},   # flat
        {"fast_ma": 110, "slow_ma": 100, "high": 100, "low": 100, "close": 100},  # BUY at 100
        {"fast_ma": 110, "slow_ma": 100, "high": 103, "low": 99, "close": 102},   # holding, no TP/SL yet
        {"fast_ma": 110, "slow_ma": 100, "high": 107, "low": 105, "close": 106},  # TP hit (>=106)
    ]
    df = _make_df(rows)
    stance, trades = run_signal_engine(df, 50, 200, sl_pct=0.02, tp_pct=0.06)
    assert list(stance) == [0, 1, 1, 0]
    assert len(trades) == 1
    assert trades[0].exit_reason == "take_profit"
    assert trades[0].entry_price == 100
    assert abs(trades[0].exit_price - 106) < 1e-6


def test_entry_on_crossover_then_stop_loss_exit():
    rows = [
        {"fast_ma": 90, "slow_ma": 100, "high": 100, "low": 100, "close": 100},   # flat
        {"fast_ma": 110, "slow_ma": 100, "high": 100, "low": 100, "close": 100},  # BUY at 100
        {"fast_ma": 110, "slow_ma": 100, "high": 99, "low": 97, "close": 98},     # SL hit (<=98)
    ]
    df = _make_df(rows)
    stance, trades = run_signal_engine(df, 50, 200, sl_pct=0.02, tp_pct=0.06)
    assert list(stance) == [0, 1, 0]
    assert len(trades) == 1
    assert trades[0].exit_reason == "stop_loss"
    assert abs(trades[0].exit_price - 98) < 1e-6


def test_stop_loss_wins_when_both_touched_same_bar():
    rows = [
        {"fast_ma": 90, "slow_ma": 100, "high": 100, "low": 100, "close": 100},
        {"fast_ma": 110, "slow_ma": 100, "high": 100, "low": 100, "close": 100},  # BUY at 100
        # Same bar touches both SL (<=98) and TP (>=106): must resolve to stop_loss.
        {"fast_ma": 110, "slow_ma": 100, "high": 110, "low": 95, "close": 105},
    ]
    df = _make_df(rows)
    stance, trades = run_signal_engine(df, 50, 200, sl_pct=0.02, tp_pct=0.06)
    assert trades[0].exit_reason == "stop_loss"


def test_no_entry_while_position_open():
    rows = [
        {"fast_ma": 90, "slow_ma": 100, "high": 100, "low": 100, "close": 100},
        {"fast_ma": 110, "slow_ma": 100, "high": 100, "low": 100, "close": 100},  # BUY
        {"fast_ma": 110, "slow_ma": 100, "high": 101, "low": 99, "close": 100},   # still holding
        {"fast_ma": 110, "slow_ma": 100, "high": 101, "low": 99, "close": 100},   # still holding
    ]
    df = _make_df(rows)
    stance, trades = run_signal_engine(df, 50, 200, sl_pct=0.02, tp_pct=0.06)
    assert list(stance) == [0, 1, 1, 1]
    assert len(trades) == 0  # position never got flat again, so no second entry possible


def test_nan_ma_bars_stay_flat():
    rows = [{"fast_ma": float("nan"), "slow_ma": float("nan"),
              "high": 100, "low": 100, "close": 100}] * 3
    df = _make_df(rows)
    stance, trades = run_signal_engine(df, 50, 200, sl_pct=0.02, tp_pct=0.06)
    assert (stance == 0).all()
    assert trades == []