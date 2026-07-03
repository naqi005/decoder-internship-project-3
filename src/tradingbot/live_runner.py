"""
Live paper-trading runner.

A long-running process that polls TradingView periodically but only *acts*
when a new daily candle has actually closed -- it never trades on the
still-forming, in-progress candle. This guarantees the live logic evaluates
the exact same rule set, against the same kind of completed-bar data, as the
historical backtest (backtest.py / strategy.py), so live behavior and
backtested behavior stay provably consistent.

No broker/exchange account is used: fills are recorded in a local JSON
ledger (ledger.py) at the live price observed when a signal fires.
"""

import logging
import time
from datetime import datetime, timezone

import pandas as pd

from . import config, indicators, ledger
from .data import clean_ohlcv
from tvDatafeed import TvDatafeed

logger = logging.getLogger("tradingbot.live")


def _fetch_recent(tv: TvDatafeed) -> pd.DataFrame:
    raw = tv.get_hist(symbol=config.SYMBOL, exchange=config.EXCHANGE,
                       interval=config.TV_INTERVAL, n_bars=config.LIVE_LOOKBACK_BARS)
    if raw is None or raw.empty:
        raise RuntimeError("tvDatafeed returned no data during live poll")
    raw = raw[["open", "high", "low", "close", "volume"]].copy()
    return clean_ohlcv(raw)


def _log_event(message: str) -> None:
    logger.info(message)
    with open(config.LIVE_LOG_PATH, "a") as f:
        f.write(f"{datetime.now(timezone.utc).isoformat()} {message}\n")


def check_and_trade(tv: TvDatafeed, state: ledger.LedgerState) -> ledger.LedgerState:
    """
    Fetch recent data, and if a new bar has closed since the last check,
    evaluate the entry/exit logic matrix exactly once against it.
    """
    df = _fetch_recent(tv)
    df = indicators.add_moving_averages(df, config.FAST_MA_PERIOD, config.SLOW_MA_PERIOD)

    if len(df) < 2:
        logger.warning("Not enough bars returned to identify a confirmed closed bar")
        return state

    # The last row may be today's still-forming candle; the second-to-last
    # row is the most recent bar guaranteed to be fully closed.
    confirmed = df.iloc[-2]
    confirmed_ts = confirmed.name.isoformat()

    if confirmed_ts == state.last_processed_bar:
        logger.debug("No new confirmed bar since last check (%s)", confirmed_ts)
        return state

    if pd.isna(confirmed["fast_ma"]) or pd.isna(confirmed["slow_ma"]):
        logger.info("Confirmed bar %s lacks enough history for both MAs yet", confirmed_ts)
        state.last_processed_bar = confirmed_ts
        ledger.save(state)
        return state

    if not state.in_position:
        if confirmed["fast_ma"] > confirmed["slow_ma"]:
            state = ledger.buy(state, price=float(confirmed["close"]), date_str=confirmed_ts)
            _log_event(f"BUY {config.SYMBOL} at {confirmed['close']:.2f} on bar {confirmed_ts}")
    else:
        tp_level = state.entry_price * (1 + config.TAKE_PROFIT_PCT)
        sl_level = state.entry_price * (1 - config.STOP_LOSS_PCT)

        if confirmed["low"] <= sl_level:
            state = ledger.sell(state, price=float(sl_level), date_str=confirmed_ts, reason="stop_loss")
            _log_event(f"SELL (stop_loss) {config.SYMBOL} at {sl_level:.2f} on bar {confirmed_ts}")
        elif confirmed["high"] >= tp_level:
            state = ledger.sell(state, price=float(tp_level), date_str=confirmed_ts, reason="take_profit")
            _log_event(f"SELL (take_profit) {config.SYMBOL} at {tp_level:.2f} on bar {confirmed_ts}")

    state.last_processed_bar = confirmed_ts
    ledger.save(state)
    return state


def run_forever(poll_seconds: int = config.LIVE_POLL_SECONDS) -> None:
    logging.basicConfig(level=logging.INFO,
                         format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    tv = TvDatafeed()
    state = ledger.load()
    logger.info("Live paper-trading runner started. In position: %s", state.in_position)

    try:
        while True:
            try:
                state = check_and_trade(tv, state)
            except Exception:
                logger.exception("Error during live poll; will retry next cycle")
            time.sleep(poll_seconds)
    except KeyboardInterrupt:
        logger.info("Live runner stopped by user.")


if __name__ == "__main__":
    run_forever()