"""
Entry point: start the live paper-trading runner.

Runs forever, polling TradingView every LIVE_POLL_SECONDS, acting only on
newly-closed daily candles. Press Ctrl+C to stop; state is persisted to
ledger/paper_ledger.json between runs.

Usage:
    python scripts/run_live.py
"""

from tradingbot import live_runner

if __name__ == "__main__":
    live_runner.run_forever()