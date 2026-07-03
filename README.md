# Project 3 — Algorithmic Trading Strategy & Backtesting

A deterministic, rules-based trading engine for BTC/USDT: a 50/200-day
moving-average crossover strategy with hardcoded asymmetric risk boundaries,
validated via Walk-Forward Optimization, plus a live paper-trading runner
that applies the identical rules to live data.

## Strategy (immutable, hardcoded in `src/tradingbot/config.py`)

- **Entry**: `IF Fast_MA(50) > Slow_MA(200) AND Position == 0 -> BUY` (long-only)
- **Exit**: `IF Unrealized Profit >= 6% -> SELL` (take-profit) /
  `IF Unrealized Loss >= 2% -> SELL` (stop-loss) — a strict 3:1 reward:risk ratio
- **Sizing**: all-in / all-out against a $10,000 virtual USDT balance, no leverage
- **Data**: 5 years of daily BTC/USDT (Binance) candles sourced from TradingView,
  gaps forward-filled (never backward-filled or interpolated — see `data.py`)
- **Validation**: Walk-Forward Optimization — 3yr train / 1yr test / 1yr step,
  with purging (train window physically ends before test begins) and a 1%
  embargo buffer, so performance is judged out-of-sample, not on memorized noise

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Usage

**Run the full backtest + Walk-Forward Optimization report:**

```powershell
python scripts/run_backtest.py
```

Writes to `reports/`:
- `full_backtest_equity.png` — equity curve & drawdown
- `full_backtest_signals.png` — price chart with entry/exit markers
- `full_backtest_report.md` — KPI summary (Sharpe, CAGR, Max Drawdown, Calmar, win rate, profit factor)
- `full_backtest_trades.csv` — full trade log
- `wfo_report.md` — per-cycle in-sample vs. out-of-sample KPI comparison

**Run the live paper-trading runner:**

```powershell
python scripts/run_live.py
```

Polls TradingView every 15 minutes but only *acts* on a newly-closed daily
candle, applying the exact same entry/exit logic as the backtest. No
exchange account or API key is used — fills are recorded in a local virtual
ledger at `ledger/paper_ledger.json`, with a human-readable trade log at
`ledger/live_trades.log`. Press `Ctrl+C` to stop; state persists across
restarts. Leave it running in a terminal (or as a background process) to
keep it watching the market.

**Run tests:**

```powershell
pytest tests/ -v
```

## Design notes / assumptions worth knowing

- **Look-ahead bias guard**: `strategy_return[t] = market_return[t] * stance[t-1]`
  (see `backtest.py`) — a signal decided using bar *t*'s data can only earn
  the return realized after bar *t*, never during it.
- **Same-bar TP/SL collision**: if a single day's range touches both the
  take-profit and stop-loss levels, the engine conservatively resolves it as
  a stop-loss (daily OHLC can't reveal which was touched first intraday;
  this never overstates the strategy's edge).
- **Annualization**: Sharpe/CAGR use 365 periods/year (BTC trades 24/7),
  not the traditional 252 trading-day convention used for equities.
- **WFO is a robustness stress-test, not a parameter search**: MA periods
  and SL/TP are fixed constants per the project brief ("hardcode risk
  boundaries"), so each cycle's "in-sample" figures are a reference point,
  not a re-optimized fit — the out-of-sample figures are what actually
  validates (or invalidates) the strategy.
- **Data source caveat**: `tvDatafeed` uses anonymous (no-login) access to
  TradingView, which is unofficial and rate-limited/best-effort. Historical
  data is cached to `data/*.csv` after the first fetch.

## Project layout

```
src/tradingbot/
  config.py        hardcoded strategy constants
  data.py           TradingView fetch + ffill cleaning pipeline
  indicators.py     moving averages
  strategy.py       entry/exit if/else logic engine (stateful)
  backtest.py       vectorized equity curve + KPI simulation
  wfo.py            walk-forward optimization (purge + embargo)
  metrics.py        Sharpe, CAGR, Max Drawdown, Calmar, win rate, profit factor
  reporting.py      plots + markdown/CSV report generation
  ledger.py         virtual paper-trading ledger (JSON-persisted)
  live_runner.py    live polling loop for paper trading
scripts/
  run_backtest.py   entry point: backtest + WFO + reports
  run_live.py       entry point: live paper-trading runner
tests/              pytest unit tests for the core logic
```