import pandas as pd
import pytest

from tradingbot import metrics
from tradingbot.strategy import Trade


def test_max_drawdown_simple():
    equity = pd.Series([100, 120, 90, 110])
    # peak 120 -> trough 90 => -25%
    assert metrics.max_drawdown(equity) == pytest.approx(-0.25)


def test_cagr_doubling_over_one_year():
    idx = pd.date_range("2024-01-01", periods=365, freq="D")
    equity = pd.Series([100] * 364 + [200], index=idx)
    result = metrics.cagr(equity, periods_per_year=365)
    assert result == pytest.approx(1.0, rel=1e-2)


def test_sharpe_zero_when_no_variance():
    returns = pd.Series([0.0, 0.0, 0.0])
    assert metrics.sharpe_ratio(returns) == 0.0


def test_win_rate_and_profit_factor():
    trades = [
        Trade(None, 100, None, 110, "take_profit", 0.10),
        Trade(None, 100, None, 95, "stop_loss", -0.05),
        Trade(None, 100, None, 106, "take_profit", 0.06),
    ]
    assert metrics.win_rate(trades) == pytest.approx(2 / 3)
    assert metrics.profit_factor(trades) == pytest.approx((0.10 + 0.06) / 0.05)


def test_profit_factor_no_losses_is_infinite():
    trades = [Trade(None, 100, None, 110, "take_profit", 0.10)]
    assert metrics.profit_factor(trades) == float("inf")


def test_calmar_ratio():
    idx = pd.date_range("2024-01-01", periods=365, freq="D")
    equity = pd.Series([100] * 364 + [200], index=idx)
    result = metrics.calmar_ratio(equity, periods_per_year=365)
    # No drawdown in this monotonic series until final jump -> max_drawdown == 0
    assert result == 0.0