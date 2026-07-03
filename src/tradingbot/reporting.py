"""Plots and KPI report generation for a backtest / WFO run."""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import config, metrics


def plot_equity_and_drawdown(bt_df: pd.DataFrame, title: str, out_path: str) -> None:
    equity = bt_df["equity_curve"]
    drawdown = (equity - equity.cummax()) / equity.cummax()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                                    gridspec_kw={"height_ratios": [3, 1]})

    ax1.plot(equity.index, equity.values, color="#1f9dbf", linewidth=1.5)
    ax1.set_title(f"{title} — Equity Curve")
    ax1.set_ylabel("Equity (USDT)")
    ax1.grid(alpha=0.3)

    ax2.fill_between(drawdown.index, drawdown.values * 100, 0, color="#d9534f", alpha=0.6)
    ax2.set_title("Drawdown")
    ax2.set_ylabel("Drawdown (%)")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_price_with_signals(bt_df: pd.DataFrame, trades: list, title: str, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(bt_df.index, bt_df["close"], color="#888888", linewidth=0.8, label="Close")
    ax.plot(bt_df.index, bt_df["fast_ma"], color="#1f9dbf", linewidth=1.0, label="Fast MA")
    ax.plot(bt_df.index, bt_df["slow_ma"], color="#e08214", linewidth=1.0, label="Slow MA")

    entries = [tr.entry_date for tr in trades]
    entry_prices = [tr.entry_price for tr in trades]
    exits = [tr.exit_date for tr in trades]
    exit_prices = [tr.exit_price for tr in trades]
    exit_colors = ["#2ca02c" if tr.exit_reason == "take_profit" else "#d62728" for tr in trades]

    ax.scatter(entries, entry_prices, marker="^", color="#2ca02c", s=60, zorder=5, label="Entry")
    ax.scatter(exits, exit_prices, marker="v", color=exit_colors, s=60, zorder=5, label="Exit")

    ax.set_title(f"{title} — Price & Signals")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _fmt_kpis(kpis: dict) -> str:
    return (
        f"| Metric | Value |\n"
        f"|---|---|\n"
        f"| Total Trades | {kpis['total_trades']} |\n"
        f"| Win Rate | {kpis['win_rate']:.1%} |\n"
        f"| Profit Factor | {kpis['profit_factor']:.2f} |\n"
        f"| Sharpe Ratio | {kpis['sharpe_ratio']:.2f} |\n"
        f"| CAGR | {kpis['cagr']:.2%} |\n"
        f"| Max Drawdown | {kpis['max_drawdown']:.2%} |\n"
        f"| Calmar Ratio | {kpis['calmar_ratio']:.2f} |\n"
        f"| Final Equity | {kpis['final_equity']:.2f} USDT |\n"
        f"| Total Return | {kpis['total_return_pct']:.2%} |\n"
    )


def write_backtest_report(bt_result, out_path: str) -> None:
    lines = [
        f"# Backtest Report — {config.EXCHANGE}:{config.SYMBOL}",
        "",
        f"Fast MA: {config.FAST_MA_PERIOD} | Slow MA: {config.SLOW_MA_PERIOD} | "
        f"SL: {config.STOP_LOSS_PCT:.1%} | TP: {config.TAKE_PROFIT_PCT:.1%} | "
        f"Initial Capital: {config.INITIAL_CAPITAL:.2f} USDT",
        "",
        _fmt_kpis(bt_result.kpis),
    ]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def write_wfo_report(wfo_report, out_path: str) -> None:
    lines = [f"# Walk-Forward Optimization Report — {config.EXCHANGE}:{config.SYMBOL}", ""]
    for cycle in wfo_report.cycles:
        lines.append(f"## Cycle {cycle.cycle_id}")
        lines.append(f"Train: {cycle.train_start.date()} -> {cycle.train_end.date()} "
                      f"(in-sample reference)")
        lines.append(_fmt_kpis(cycle.train_result.kpis))
        lines.append(f"Test: {cycle.test_start.date()} -> {cycle.test_end.date()} "
                      f"(out-of-sample validation)")
        lines.append(_fmt_kpis(cycle.test_result.kpis))
        lines.append("")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def write_trades_csv(trades: list, out_path: str) -> None:
    rows = [{
        "entry_date": tr.entry_date, "entry_price": tr.entry_price,
        "exit_date": tr.exit_date, "exit_price": tr.exit_price,
        "exit_reason": tr.exit_reason, "pnl_pct": tr.pnl_pct,
    } for tr in trades]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)