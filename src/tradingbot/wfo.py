"""
Walk-Forward Optimization (WFO): the stress test that proves (or disproves)
that the strategy generalizes instead of having memorized historical noise.

Standard random k-fold cross-validation is invalid for financial time-series:
market data is autocorrelated, so randomly shuffled folds destroy chronology
and leak future information into training. Instead this module rolls a
train -> lock -> test window forward through the data:

    Cycle N: [-------- in-sample train --------][purge+embargo][-- out-of-sample test --]

Two leakage-prevention techniques are applied at every train/test boundary:

  * Purging: the training window is confined to data strictly before the test
    window begins, so the signal engine (which is stateful/sequential) never
    observes a single bar of test data while forming its training-window
    trade log. A trade cannot "overlap" the boundary because the engine
    physically cannot see across it.
  * Embargo: an additional fixed buffer -- WFO_EMBARGO_PCT of the total
    dataset length -- is trimmed off the *end* of the training window (i.e.
    immediately before the test window starts) as an extra safety margin
    against the ripple effects of large moves near the boundary.

Indicators (moving averages) are computed once over the *entire* dataset
before slicing into cycles: knowing the last 200 days of closing prices as of
the start of a test window is real, available information in live trading,
not a leak. Each cycle's signal engine still starts from a flat position
(Position == 0), so training and test performance are measured independently
per cycle.
"""

from dataclasses import dataclass, field

import pandas as pd

from . import backtest, config, indicators


@dataclass
class WfoCycle:
    cycle_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp     # after purge + embargo trim
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    train_result: backtest.BacktestResult
    test_result: backtest.BacktestResult


@dataclass
class WfoReport:
    cycles: list[WfoCycle] = field(default_factory=list)


def run_walk_forward(df: pd.DataFrame,
                      train_years: int = config.WFO_TRAIN_YEARS,
                      test_years: int = config.WFO_TEST_YEARS,
                      step_years: int = config.WFO_STEP_YEARS,
                      embargo_pct: float = config.WFO_EMBARGO_PCT,
                      bars_per_year: int = config.BARS_PER_YEAR) -> WfoReport:
    """Run rolling walk-forward cycles over df, returning per-cycle results."""
    full = indicators.add_moving_averages(df, config.FAST_MA_PERIOD, config.SLOW_MA_PERIOD)

    total_bars = len(full)
    train_bars = train_years * bars_per_year
    test_bars = test_years * bars_per_year
    step_bars = step_years * bars_per_year
    embargo_bars = max(1, round(embargo_pct * total_bars))

    report = WfoReport()
    cycle_id = 0
    train_start_idx = 0

    while True:
        raw_train_end_idx = train_start_idx + train_bars
        test_start_idx = raw_train_end_idx
        test_end_idx = test_start_idx + test_bars

        if test_end_idx > total_bars:
            break

        purged_embargoed_train_end_idx = raw_train_end_idx - embargo_bars

        train_slice = full.iloc[train_start_idx:purged_embargoed_train_end_idx]
        test_slice = full.iloc[test_start_idx:test_end_idx]

        train_result = backtest.run_backtest_on_indicators(train_slice)
        test_result = backtest.run_backtest_on_indicators(test_slice)

        report.cycles.append(WfoCycle(
            cycle_id=cycle_id,
            train_start=train_slice.index[0],
            train_end=train_slice.index[-1],
            test_start=test_slice.index[0],
            test_end=test_slice.index[-1],
            train_result=train_result,
            test_result=test_result,
        ))

        cycle_id += 1
        train_start_idx += step_bars

    return report