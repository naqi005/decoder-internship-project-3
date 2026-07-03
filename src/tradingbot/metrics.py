"""Key Performance Indicators for evaluating the simulated equity curve."""

import numpy as np
import pandas as pd

from . import config


def sharpe_ratio(daily_returns: pd.Series, periods_per_year: int = config.BARS_PER_YEAR) -> float:
    """Annualized Sharpe Ratio, assuming a 0% risk-free rate."""
    std = daily_returns.std()
    if std == 0 or np.isnan(std):
        return 0.0
    return (daily_returns.mean() / std) * np.sqrt(periods_per_year)


def cagr(equity_curve: pd.Series, periods_per_year: int = config.BARS_PER_YEAR) -> float:
    """Compound Annual Growth Rate over the equity curve's full span."""
    start, end = equity_curve.iloc[0], equity_curve.iloc[-1]
    n_periods = len(equity_curve)
    if start <= 0 or n_periods == 0:
        return 0.0
    years = n_periods / periods_per_year
    if years <= 0:
        return 0.0
    return (end / start) ** (1 / years) - 1


def max_drawdown(equity_curve: pd.Series) -> float:
    """Largest peak-to-trough decline, expressed as a negative fraction."""
    running_max = equity_curve.cummax()
    drawdown = (equity_curve - running_max) / running_max
    return drawdown.min()


def calmar_ratio(equity_curve: pd.Series, periods_per_year: int = config.BARS_PER_YEAR) -> float:
    """CAGR divided by the absolute Maximum Drawdown."""
    mdd = max_drawdown(equity_curve)
    if mdd == 0:
        return 0.0
    return cagr(equity_curve, periods_per_year) / abs(mdd)


def win_rate(trades: list) -> float:
    if not trades:
        return 0.0
    wins = sum(1 for tr in trades if tr.pnl_pct > 0)
    return wins / len(trades)


def profit_factor(trades: list) -> float:
    gains = sum(tr.pnl_pct for tr in trades if tr.pnl_pct > 0)
    losses = abs(sum(tr.pnl_pct for tr in trades if tr.pnl_pct < 0))
    if losses == 0:
        return float("inf") if gains > 0 else 0.0
    return gains / losses


def summarize(equity_curve: pd.Series, daily_returns: pd.Series, trades: list,
              periods_per_year: int = config.BARS_PER_YEAR) -> dict:
    """Compute the full KPI set for a given equity curve / trade log."""
    return {
        "total_trades": len(trades),
        "win_rate": win_rate(trades),
        "profit_factor": profit_factor(trades),
        "sharpe_ratio": sharpe_ratio(daily_returns, periods_per_year),
        "cagr": cagr(equity_curve, periods_per_year),
        "max_drawdown": max_drawdown(equity_curve),
        "calmar_ratio": calmar_ratio(equity_curve, periods_per_year),
        "final_equity": equity_curve.iloc[-1],
        "total_return_pct": equity_curve.iloc[-1] / equity_curve.iloc[0] - 1,
    }