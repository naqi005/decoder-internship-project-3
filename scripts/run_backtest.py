"""
Entry point: fetch historical data, run the full backtest, run the
Walk-Forward Optimization stress test, and write all reports/plots.

Usage:
    python scripts/run_backtest.py
"""

import logging
import os

from tradingbot import backtest, config, data, reporting, wfo


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                         format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    print(f"Fetching {config.HISTORY_YEARS} years of {config.EXCHANGE}:{config.SYMBOL} "
          f"daily data from TradingView...")
    df = data.fetch_historical()
    print(f"Loaded {len(df)} bars: {df.index.min().date()} -> {df.index.max().date()}")

    print("\nRunning full-history backtest...")
    result = backtest.run_backtest(df)
    for k, v in result.kpis.items():
        print(f"  {k}: {v}")

    reporting.plot_equity_and_drawdown(
        result.df, "Full Backtest",
        os.path.join(config.REPORTS_DIR, "full_backtest_equity.png"))
    reporting.plot_price_with_signals(
        result.df, result.trades, "Full Backtest",
        os.path.join(config.REPORTS_DIR, "full_backtest_signals.png"))
    reporting.write_backtest_report(
        result, os.path.join(config.REPORTS_DIR, "full_backtest_report.md"))
    reporting.write_trades_csv(
        result.trades, os.path.join(config.REPORTS_DIR, "full_backtest_trades.csv"))

    print("\nRunning Walk-Forward Optimization stress test...")
    wfo_report = wfo.run_walk_forward(df)
    for cycle in wfo_report.cycles:
        print(f"\nCycle {cycle.cycle_id}: "
              f"train {cycle.train_start.date()}->{cycle.train_end.date()}, "
              f"test {cycle.test_start.date()}->{cycle.test_end.date()}")
        print(f"  In-sample  Sharpe={cycle.train_result.kpis['sharpe_ratio']:.2f} "
              f"CAGR={cycle.train_result.kpis['cagr']:.2%} "
              f"MaxDD={cycle.train_result.kpis['max_drawdown']:.2%}")
        print(f"  Out-sample Sharpe={cycle.test_result.kpis['sharpe_ratio']:.2f} "
              f"CAGR={cycle.test_result.kpis['cagr']:.2%} "
              f"MaxDD={cycle.test_result.kpis['max_drawdown']:.2%}")

    reporting.write_wfo_report(wfo_report, os.path.join(config.REPORTS_DIR, "wfo_report.md"))

    print(f"\nReports written to ./{config.REPORTS_DIR}/")


if __name__ == "__main__":
    main()