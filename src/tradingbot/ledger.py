"""
Virtual paper-trading ledger.

Tracks a local, file-persisted cash/position balance so the live runner can
be stopped and restarted without losing state. No real exchange account or
API key is involved -- fills are simulated at the live price observed at
signal time, applying the identical all-in/all-out sizing rule used in the
backtest.
"""

import json
import os
from dataclasses import asdict, dataclass, field

from . import config


@dataclass
class LedgerState:
    cash: float = config.INITIAL_CAPITAL
    position_units: float = 0.0
    entry_price: float | None = None
    entry_date: str | None = None
    last_processed_bar: str | None = None
    trade_log: list = field(default_factory=list)

    @property
    def in_position(self) -> bool:
        return self.position_units > 0


def load(path: str = config.LEDGER_PATH) -> LedgerState:
    if not os.path.exists(path):
        return LedgerState()
    with open(path, "r") as f:
        raw = json.load(f)
    return LedgerState(**raw)


def save(state: LedgerState, path: str = config.LEDGER_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(asdict(state), f, indent=2, default=str)


def buy(state: LedgerState, price: float, date_str: str) -> LedgerState:
    """All-in: deploy 100% of available cash into the position."""
    if state.in_position:
        raise ValueError("Cannot BUY while already in a position")
    state.position_units = state.cash / price
    state.entry_price = price
    state.entry_date = date_str
    state.cash = 0.0
    return state


def sell(state: LedgerState, price: float, date_str: str, reason: str) -> LedgerState:
    """All-out: liquidate the entire position back to cash and log the trade."""
    if not state.in_position:
        raise ValueError("Cannot SELL while flat")
    proceeds = state.position_units * price
    pnl_pct = price / state.entry_price - 1
    state.trade_log.append({
        "entry_date": state.entry_date,
        "entry_price": state.entry_price,
        "exit_date": date_str,
        "exit_price": price,
        "exit_reason": reason,
        "pnl_pct": pnl_pct,
    })
    state.cash = proceeds
    state.position_units = 0.0
    state.entry_price = None
    state.entry_date = None
    return state


def equity(state: LedgerState, current_price: float) -> float:
    if state.in_position:
        return state.position_units * current_price
    return state.cash