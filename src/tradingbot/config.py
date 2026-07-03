"""
Immutable strategy constants for Project 3: Algorithmic Trading Strategy & Backtesting.

Per the project brief, risk boundaries and logic thresholds are hardcoded
(not runtime-configurable) so the system behaves as a strictly deterministic,
rules-based engine with zero discretionary tuning at execution time.
"""

from tvDatafeed import Interval

# --- Market ---
SYMBOL = "BTCUSDT"
EXCHANGE = "BINANCE"
TV_INTERVAL = Interval.in_daily
BARS_PER_YEAR = 365  # crypto trades 24/7/365, used for annualizing Sharpe/CAGR

# --- Historical data window ---
HISTORY_YEARS = 5
HISTORY_BARS = HISTORY_YEARS * BARS_PER_YEAR  # 1825 daily bars

# --- Entry logic: Golden/Death Cross ---
FAST_MA_PERIOD = 50
SLOW_MA_PERIOD = 200

# --- Exit logic: asymmetric risk boundaries (3:1 reward:risk) ---
STOP_LOSS_PCT = 0.02   # 2% below entry
TAKE_PROFIT_PCT = 0.06  # 6% above entry (3:1 ratio)

# --- Capital / position sizing ---
INITIAL_CAPITAL = 10_000.0  # USDT, virtual
# All-in / all-out: a BUY signal deploys 100% of available cash;
# a SELL (TP or SL) liquidates the entire position back to cash. No leverage.

# --- Walk-Forward Optimization ---
WFO_TRAIN_YEARS = 3
WFO_TEST_YEARS = 1
WFO_STEP_YEARS = 1
WFO_EMBARGO_PCT = 0.01  # 1% of total dataset length, buffer after each test window

# --- Live paper-trading runner ---
LIVE_POLL_SECONDS = 900  # 15 minutes; only *acts* when a new daily bar closes
LIVE_LOOKBACK_BARS = SLOW_MA_PERIOD + 50  # enough history to compute the slow MA safely
LEDGER_PATH = "ledger/paper_ledger.json"
LIVE_LOG_PATH = "ledger/live_trades.log"

# --- Output paths ---
REPORTS_DIR = "reports"
DATA_CACHE_DIR = "data"
