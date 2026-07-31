"""
prop_rules.py

Tradeify Select $50K account rules, modeled precisely.

This module is deliberately standalone and dependency-light so the rules can be
unit-tested in isolation. The RL environment (prop_env.py) wraps this; it does not
reimplement it.

Confirmed rule set (Tradeify Select 50K, verified 2026-07-26):
  - Starting balance         $50,000
  - Profit target            +$3,000  -> pass at $53,000
  - Trailing max drawdown    $2,000, END-OF-DAY trailing on peak closing balance
  - Drawdown lock            once EOD balance >= $52,100, floor locks at $50,100 forever
  - Daily loss limit         none on standard Select; $1,000 on "Select Daily" (flag)
  - Max position             40 micros (we cap far lower via risk budget)
  - Min trading days         3
  - Flat by                  4:59 PM ET daily (12:59 PM ET holidays) - no overnight

Key subtlety: the trailing drawdown follows the peak *end-of-day* balance, not the
intraday peak. Intraday heat does NOT move the floor, which is strategically important:
the agent may take intraday drawdown as long as it closes above the floor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class AccountStatus(str, Enum):
    ACTIVE = "active"
    PASSED = "passed"
    BLOWN = "blown"


@dataclass
class PropConfig:
    """Tradeify Select 50K parameters. Defaults = standard Select."""

    starting_balance: float = 50_000.0
    profit_target: float = 3_000.0
    trailing_drawdown: float = 2_000.0

    # Floor stops trailing once EOD balance reaches this level.
    lock_trigger_balance: float = 52_100.0
    locked_floor: float = 50_100.0

    # None = standard Select (no daily loss limit). Set 1000.0 for "Select Daily".
    daily_loss_limit: float | None = None

    max_contracts: int = 40
    min_trading_days: int = 3

    # Consistency: no single day may exceed this share of cumulative profit (eval only).
    consistency_pct: float = 0.40
    consistency_enabled: bool = True

    # --- Our self-imposed risk budget (balanced stance; tuned during training) ---
    max_risk_per_trade: float = 150.0
    self_daily_stop: float = 400.0
    self_daily_profit_cap: float = 1_000.0
    max_contracts_self: int = 3

    @property
    def target_balance(self) -> float:
        return self.starting_balance + self.profit_target


@dataclass
class PropAccount:
    """
    Stateful Tradeify account. Feed it realized PnL as trades close, then call
    end_of_day() to settle. All dollar amounts.
    """

    config: PropConfig = field(default_factory=PropConfig)

    balance: float = field(init=False)
    peak_eod_balance: float = field(init=False)
    drawdown_floor: float = field(init=False)
    floor_locked: bool = field(init=False, default=False)

    status: AccountStatus = field(init=False, default=AccountStatus.ACTIVE)

    day_index: int = field(init=False, default=0)
    trading_days: int = field(init=False, default=0)
    daily_pnl: float = field(init=False, default=0.0)
    daily_pnl_history: list[float] = field(init=False, default_factory=list)
    n_trades_today: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        c = self.config
        self.balance = c.starting_balance
        self.peak_eod_balance = c.starting_balance
        self.drawdown_floor = c.starting_balance - c.trailing_drawdown

    # ---------------------------------------------------------------- properties

    @property
    def buffer_to_floor(self) -> float:
        """Dollars between current balance and the drawdown floor. <=0 means dead."""
        return self.balance - self.drawdown_floor

    @property
    def buffer_to_target(self) -> float:
        return self.config.target_balance - self.balance

    @property
    def is_active(self) -> bool:
        return self.status == AccountStatus.ACTIVE

    @property
    def total_profit(self) -> float:
        return self.balance - self.config.starting_balance

    # ------------------------------------------------------------------- trading

    def can_trade(self) -> bool:
        """False if the account is done, or our self-imposed daily limits are hit."""
        if not self.is_active:
            return False
        c = self.config
        if c.daily_loss_limit is not None and self.daily_pnl <= -c.daily_loss_limit:
            return False
        if self.daily_pnl <= -c.self_daily_stop:
            return False
        if self.daily_pnl >= c.self_daily_profit_cap:
            return False
        return True

    def max_size_allowed(self, risk_per_contract: float) -> int:
        """
        Largest contract count whose total risk stays within the per-trade budget,
        our self-imposed cap, and the remaining buffer to the floor.
        """
        if risk_per_contract <= 0:
            return 0
        c = self.config
        by_budget = int(c.max_risk_per_trade // risk_per_contract)
        # Never risk more than half the remaining buffer on a single trade.
        by_buffer = int(max(self.buffer_to_floor, 0.0) * 0.5 // risk_per_contract)
        return max(0, min(by_budget, by_buffer, c.max_contracts_self, c.max_contracts))

    def apply_trade(self, pnl: float) -> None:
        """Apply a closed trade's realized PnL (already net of fees/slippage)."""
        if not self.is_active:
            return
        self.balance += pnl
        self.daily_pnl += pnl
        self.n_trades_today += 1

    # ------------------------------------------------------------- day lifecycle

    def end_of_day(self) -> AccountStatus:
        """
        Settle the day: check the floor, then trail it upward on a new peak.
        Order matters — the breach check uses the OLD floor.
        """
        if not self.is_active:
            return self.status

        if self.n_trades_today > 0:
            self.trading_days += 1

        # 1) Breach check against the floor as it stood during the day.
        if self.balance <= self.drawdown_floor:
            self.status = AccountStatus.BLOWN
            self._roll_day()
            return self.status

        # 2) Trail the floor up on a new peak EOD balance (unless locked).
        if self.balance > self.peak_eod_balance:
            self.peak_eod_balance = self.balance
            if not self.floor_locked:
                if self.balance >= self.config.lock_trigger_balance:
                    self.drawdown_floor = self.config.locked_floor
                    self.floor_locked = True
                else:
                    self.drawdown_floor = self.balance - self.config.trailing_drawdown

        # 3) Pass check (requires the minimum trading days).
        if (self.balance >= self.config.target_balance
                and self.trading_days >= self.config.min_trading_days
                and self.consistency_ok()):
            self.status = AccountStatus.PASSED

        self._roll_day()
        return self.status

    def _roll_day(self) -> None:
        self.daily_pnl_history.append(self.daily_pnl)
        self.daily_pnl = 0.0
        self.n_trades_today = 0
        self.day_index += 1

    # --------------------------------------------------------------- consistency

    def consistency_ok(self) -> bool:
        """
        40% rule: no single winning day may exceed 40% of cumulative profit.
        Only meaningful while in profit.
        """
        c = self.config
        if not c.consistency_enabled:
            return True
        profit = self.total_profit
        if profit <= 0:
            return True
        best_day = max(self.daily_pnl_history + [self.daily_pnl], default=0.0)
        return best_day <= c.consistency_pct * profit

    def consistency_headroom(self) -> float:
        """
        Max additional profit allowed today before breaking the 40% rule.
        Used to shape the agent's daily profit ceiling.
        """
        c = self.config
        if not c.consistency_enabled:
            return float("inf")
        # Solve: daily_pnl <= pct * (total_profit_after)
        # Approximate with current totals; conservative.
        profit = max(self.total_profit, 0.0)
        allowed = c.consistency_pct * profit
        return max(allowed - self.daily_pnl, 0.0)

    # -------------------------------------------------------------------- report

    def summary(self) -> dict:
        return {
            "status": self.status.value,
            "balance": round(self.balance, 2),
            "profit": round(self.total_profit, 2),
            "floor": round(self.drawdown_floor, 2),
            "floor_locked": self.floor_locked,
            "buffer_to_floor": round(self.buffer_to_floor, 2),
            "buffer_to_target": round(self.buffer_to_target, 2),
            "days": self.day_index,
            "trading_days": self.trading_days,
        }


# ---------------------------------------------------------------------------
# Contract specs
# ---------------------------------------------------------------------------

# Micro futures: dollars per index point, and tick size.
CONTRACT_SPECS = {
    "MES": {"dollars_per_point": 5.0,  "tick_size": 0.25, "commission_rt": 1.24},
    "MNQ": {"dollars_per_point": 2.0,  "tick_size": 0.25, "commission_rt": 1.24},
}

# Map our Dukascopy proxy instruments to the contract they stand in for.
PROXY_TO_CONTRACT = {
    "USA500": "MES",
    "USATEC": "MNQ",
}


def points_to_dollars(points: float, contract: str, n_contracts: int = 1) -> float:
    return points * CONTRACT_SPECS[contract]["dollars_per_point"] * n_contracts


def round_to_tick(price: float, contract: str) -> float:
    ts = CONTRACT_SPECS[contract]["tick_size"]
    return round(price / ts) * ts
