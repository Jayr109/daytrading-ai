"""Tradeify Select 50K, evaluation through funded Flex payouts.

`Account` is a stateful account that one evaluation attempt lives in, from day one of the
eval through funded payouts. The same class is used for:

* Monte Carlo pass rates, run on bootstrapped sequences of an agent's historical days
* the chronological paper attempts the bot keeps running on real futures days

Rules, from autobot.config.RULES:
  eval   : +$3,000 target, $2,000 EOD trailing floor (locks at $50,100 once EOD >= $52,100),
           best day <= 40% of profit, >= 3 trading days. Breach is checked intraday
           against that day's floor (the stricter reading).
  funded : same floor mechanics, the floor also locks at the first payout. A payout can be
           requested after 5 winning days (>= $150) in the cycle: 50% of profit, capped at
           $2,500, minimum $250. The trader keeps 90%.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .config import RULES


@dataclass
class RiskPlan:
    """How an agent sizes and stops itself. Part of its genome."""
    contracts: int = 1          # base size in micros
    risk_cap: float = 150.0     # max $ at risk per trade
    daily_stop: float = 400.0   # stop for the day after losing this much
    daily_cap: float = 900.0    # stop for the day after making this much (consistency)
    buffer_frac: float = 0.5    # never risk more than this share of the room to the floor


@dataclass
class Account:
    risk: RiskPlan
    phase: str = "eval"                     # eval -> funded -> blown_eval / blown_funded / done
    balance: float = RULES.start
    floor: float = RULES.start - RULES.trailing_dd
    peak_eod: float = RULES.start
    locked: bool = False
    day_pnl: float = 0.0
    day_trades: int = 0
    eval_days: int = 0
    trading_days: int = 0
    day_history: list = field(default_factory=list)
    funded_days: int = 0
    win_days_cycle: int = 0
    payouts: list = field(default_factory=list)
    log: list = field(default_factory=list)  # (phase, balance, floor) per EOD
    _eval_profit: float = 0.0

    # ------------------------------------------------------------------ intraday
    @property
    def active(self) -> bool:
        return self.phase in ("eval", "funded")

    def can_trade(self) -> bool:
        r = self.risk
        return self.active and -r.daily_stop < self.day_pnl < r.daily_cap

    def size(self, risk_pc: float) -> int:
        if risk_pc <= 0 or not self.can_trade():
            return 0
        room = self.balance - self.floor
        n = min(self.risk.contracts,
                int(self.risk.risk_cap // risk_pc),
                int(self.risk.buffer_frac * room // risk_pc),
                RULES.max_micros)
        return max(n, 0)

    def trade(self, pnl_pc: float, risk_pc: float) -> float:
        """Take one trade if the plan allows it. Returns the $ result (0 if skipped)."""
        n = self.size(risk_pc)
        if n == 0:
            return 0.0
        pnl = pnl_pc * n
        self.balance += pnl
        self.day_pnl += pnl
        self.day_trades += 1
        if self.balance <= self.floor:        # intraday breach of today's floor
            if self.phase == "eval":
                self._eval_profit = self.balance - RULES.start
            self.phase = "blown_eval" if self.phase == "eval" else "blown_funded"
        return pnl

    # ------------------------------------------------------------------ end of day
    def end_day(self) -> None:
        if self.phase in ("eval", "funded"):
            if self.day_trades:
                self.trading_days += 1
            self._trail()
            if self.phase == "eval":
                self.eval_days += 1
                self._eval_profit = self.balance - RULES.start
                self.day_history.append(self.day_pnl)
                self._check_pass()
            else:
                self.funded_days += 1
                if self.day_pnl >= RULES.flex_win_threshold:
                    self.win_days_cycle += 1
                self._maybe_payout()
                if self.funded_days >= RULES.funded_horizon_days:
                    self.phase = "done"
        self.log.append((self.phase, self.balance, self.floor))
        self.day_pnl = 0.0
        self.day_trades = 0

    def _trail(self) -> None:
        if self.balance > self.peak_eod:
            self.peak_eod = self.balance
            if not self.locked:
                if self.balance >= RULES.lock_trigger:
                    self.floor, self.locked = RULES.locked_floor, True
                else:
                    self.floor = self.balance - RULES.trailing_dd

    def _check_pass(self) -> None:
        profit = self.balance - RULES.start
        if (profit >= RULES.profit_target and self.trading_days >= RULES.min_days
                and max(self.day_history) <= RULES.consistency_pct * profit):
            # funded account starts fresh at $50,000
            self.phase = "funded"
            self.balance = RULES.start
            self.floor = RULES.start - RULES.trailing_dd
            self.peak_eod = RULES.start
            self.locked = False
            self.trading_days = 0
        elif self.eval_days >= RULES.eval_max_days:
            self.phase = "timeout"

    def _maybe_payout(self) -> None:
        profit = self.balance - RULES.start
        if self.win_days_cycle < RULES.flex_win_days or profit <= 0:
            return
        req = min(RULES.flex_payout_share * profit, RULES.flex_payout_cap)
        if req < RULES.min_payout:
            return
        self.balance -= req
        self.payouts.append(req)
        self.win_days_cycle = 0
        self.floor, self.locked = RULES.locked_floor, True

    # ------------------------------------------------------------------ summary
    @property
    def passed(self) -> bool:
        return self.phase in ("funded", "blown_funded", "done")

    def fees(self) -> float:
        return RULES.eval_fee * max(1, math.ceil(self.eval_days / 21))

    def net_to_trader(self) -> float:
        return RULES.profit_split * sum(self.payouts) - self.fees()


# ---------------------------------------------------------------------- Monte Carlo
def bootstrap_paths(n_days: int, n_paths: int, length: int, seed: int,
                    block: float = 5.0) -> np.ndarray:
    """Stationary block bootstrap of day indices. Same seed -> same paths, so an agent
    and its random-entry twin are judged on identical sequences of market days."""
    rng = np.random.default_rng(seed)
    out = np.empty((n_paths, length), np.int32)
    p = 1.0 / block
    for i in range(n_paths):
        d = rng.integers(n_days)
        for k in range(length):
            out[i, k] = d
            d = rng.integers(n_days) if rng.random() < p else (d + 1) % n_days
    return out


def run_attempt(day_trades: list, path: np.ndarray, risk: RiskPlan) -> Account:
    acct = Account(risk=risk)
    for d in path:
        pnl_pc, risk_pc = day_trades[d]
        for k in range(len(pnl_pc)):
            if not acct.can_trade():
                break
            acct.trade(pnl_pc[k], risk_pc[k])
        acct.end_day()
        if not acct.active:
            break
    return acct


def pass_stats(day_trades: list, risk: RiskPlan, n_paths: int = 300, seed: int = 11) -> dict:
    """Pass rate, payouts and expected $ per attempt on bootstrapped day sequences."""
    if not day_trades:
        return empty_stats()
    length = RULES.eval_max_days + RULES.funded_horizon_days
    paths = bootstrap_paths(len(day_trades), n_paths, length, seed)
    accts = [run_attempt(day_trades, p, risk) for p in paths]
    passed = [a for a in accts if a.passed]
    n = len(accts)
    k = len(passed)
    # Wilson interval on the attempt pass rate (paths overlap, so this is optimistic)
    z = 1.96
    centre = (k + z * z / 2) / (n + z * z)
    half = z * math.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return {
        "attempts": n,
        "pass_rate": k / n,
        "pass_ci": [max(0.0, centre - half), min(1.0, centre + half)],
        "blow_rate": sum(a.phase == "blown_eval" for a in accts) / n,
        "timeout_rate": sum(a.phase == "timeout" for a in accts) / n,
        "median_days_to_pass": float(np.median([a.eval_days for a in passed])) if passed else None,
        "payouts_per_pass": float(np.mean([len(a.payouts) for a in passed])) if passed else 0.0,
        "payout_usd_per_pass": float(np.mean([RULES.profit_split * sum(a.payouts) for a in passed])) if passed else 0.0,
        "funded_survival": (sum(a.phase == "done" for a in passed) / k) if k else 0.0,
        "ev_per_attempt": float(np.mean([a.net_to_trader() for a in accts])),
        "continuous_payout_rate": (sum(len(a.payouts) >= 3 for a in passed) / n),
        # how far eval attempts got toward the target (1 = passed, <0 = lost money); a smooth
        # signal for evolution while pass rates are still mostly zero
        "progress": float(np.mean([1.0 if a.passed else
                                   max(-1.0, min(1.0, a._eval_profit / RULES.profit_target)) for a in accts])),
    }


def empty_stats() -> dict:
    return {"attempts": 0, "pass_rate": 0.0, "pass_ci": [0, 0], "blow_rate": 0.0,
            "timeout_rate": 0.0, "median_days_to_pass": None, "payouts_per_pass": 0.0,
            "payout_usd_per_pass": 0.0, "funded_survival": 0.0,
            "ev_per_attempt": -RULES.eval_fee, "continuous_payout_rate": 0.0, "progress": 0.0}
