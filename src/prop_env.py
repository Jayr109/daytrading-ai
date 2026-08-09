"""
prop_env.py

Gymnasium tick-replay environment for training a drawdown-aware trading agent
against real Tradeify Select $50K rules.

Design principles (these are the whole point of the rebuild):

  1. NO LOOKAHEAD. The agent sees only bars up to and including the current step.
     Decisions are made mid-move, exactly as they would be live — the wick is still
     forming, and the agent must commit without knowing whether it bounces.

  2. HONEST FILLS. Entries fill at the next bar's open plus slippage. Stops and
     targets are checked against each intervening bar's high/low. When a bar
     contains BOTH the stop and the target, the STOP is assumed to fill first —
     the pessimistic, non-self-flattering choice.

  3. RULES ARE REAL. Account state is delegated to prop_rules.PropAccount, which is
     independently unit-tested. The env never reimplements the rules.

  4. FLAT BY CLOSE. Tradeify forbids overnight positions. Any open position is
     force-closed near the session end, as it would be live.

One episode = one trading day. An evaluation attempt = many episodes sharing one
PropAccount (see `reset(new_account=False)`).

Usage:
    from prop_env import PropTradingEnv
    env = PropTradingEnv(instrument="USA500", days=[...])
    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step(action)
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from signals_rt import SignalBank
from prop_rules import (
    CONTRACT_SPECS,
    PROXY_TO_CONTRACT,
    AccountStatus,
    PropAccount,
    PropConfig,
)

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BAR_DIR = os.path.join(_ROOT, "data", "bars_1s")

# Session (Eastern). Futures RTH; matches the 8:30-15:00 CST window the
# legacy strategies were written for.
SESSION_OPEN = "09:30"
SESSION_CLOSE = "16:00"
FORCE_FLAT = "15:55"       # close out before the 4:59 PM ET hard deadline

# Detectors are primed from here so their reference levels exist by the open.
# 07:30 ET = 06:30 CST, comfortably before strategy 3's 07:00 CST zone candle.
WARMUP_OPEN = "07:30"

# Actions
ACTION_HOLD = 0
ACTION_LONG = 1
ACTION_SHORT = 2
ACTION_CLOSE = 3


@dataclass
class EnvConfig:
    instrument: str = "USA500"
    decision_interval: int = 15      # seconds between agent decisions
    lookback: int = 60               # seconds of history in the observation
    slippage_ticks: float = 1.0
    stop_atr_mult: float = 1.0
    target_atr_mult: float = 2.0
    atr_window: int = 300            # seconds for the volatility estimate
    max_steps: int | None = None
    signal_ttl: int = 300            # seconds a setup stays actionable
    use_signal_levels: bool = True   # use the setup's own stop/target

    # Reward shaping (dollars are divided by reward_scale to keep magnitudes sane)
    reward_scale: float = 100.0
    pass_bonus: float = 50.0
    blown_penalty: float = 100.0
    floor_penalty_weight: float = 2.0
    trade_cost_penalty: float = 0.02
    idle_penalty: float = 0.0005


class PropTradingEnv(gym.Env):
    """Tick-replay trading environment enforcing Tradeify Select 50K rules."""

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        instrument: str = "USA500",
        days: list[str] | None = None,
        env_config: EnvConfig | None = None,
        prop_config: PropConfig | None = None,
        random_day: bool = True,
        seed: int | None = None,
    ):
        super().__init__()

        self.cfg = env_config or EnvConfig(instrument=instrument)
        self.cfg.instrument = instrument
        self.prop_config = prop_config or PropConfig()
        self.contract = PROXY_TO_CONTRACT[instrument]
        self.cspec = CONTRACT_SPECS[self.contract]
        self.random_day = random_day
        self._rng = np.random.default_rng(seed)

        self.days = days if days is not None else self.available_days(instrument)
        if not self.days:
            raise RuntimeError(
                f"No 1s bar data found for {instrument}. Run build_dataset.py first."
            )

        self.account = PropAccount(config=self.prop_config)

        # obs: 12 market/time + 6 account/position + 6 signal features
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(24,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(4)

        self._bars: pd.DataFrame | None = None
        self._reset_position()

    # ------------------------------------------------------------------ data

    @staticmethod
    def available_days(instrument: str) -> list[str]:
        d = os.path.join(BAR_DIR, instrument)
        if not os.path.isdir(d):
            return []
        return sorted(f[:-8] for f in os.listdir(d) if f.endswith(".parquet"))

    def _load_day(self, day: str) -> pd.DataFrame:
        """
        Load one session, INCLUDING a pre-market warmup window.

        The warmup matters: strategy 3's reference level is the 07:00 CST candle
        (08:00 ET) and strategy 1 needs completed prior hourly candles. Loading only
        the 09:30 ET session made those levels unreachable, so S3 could never fire.
        Warmup bars are used to prime the detectors but are NOT tradeable — `i`
        starts at the session open.
        """
        path = os.path.join(BAR_DIR, self.cfg.instrument, f"{day}.parquet")
        bars = pd.read_parquet(path)
        et = bars.tz_convert("America/New_York")
        session = et.between_time(WARMUP_OPEN, SESSION_CLOSE)
        if session.empty:
            return session

        # Reindex onto a continuous 1-second grid so "time" is uniform and gaps
        # (illiquid seconds) forward-fill rather than silently compressing time.
        full = pd.date_range(session.index[0], session.index[-1], freq="1s")
        session = session.reindex(full).ffill().dropna()
        session.index.name = "datetime"

        # Rolling volatility (past-only) used for stop/target distances.
        rng = (session["high"] - session["low"]).rolling(
            self.cfg.atr_window, min_periods=10
        ).mean()
        session["atr"] = rng.bfill().fillna(self.cspec["tick_size"] * 4)
        return session

    # -------------------------------------------------------------- position

    def _reset_position(self) -> None:
        self.position = 0          # contracts, signed
        self.entry_price = 0.0
        self.stop_price = 0.0
        self.target_price = 0.0
        self.bars_in_trade = 0

    # ----------------------------------------------------------------- reset

    def reset(self, *, seed=None, options=None, new_account: bool = True):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        if new_account or not self.account.is_active:
            self.account = PropAccount(config=self.prop_config)

        # Pick a day with usable data.
        for _ in range(25):
            day = (self.days[self._rng.integers(len(self.days))]
                   if self.random_day else self.days[0])
            bars = self._load_day(day)
            if len(bars) > self.cfg.lookback + 100:
                break
        else:
            raise RuntimeError("Could not find a usable trading day.")

        self.day = day
        self._bars = bars
        self._flat_idx = self._force_flat_index(bars)
        self._session_idx = self._session_open_index(bars)
        self._reset_position()
        self.episode_trades = 0
        self.episode_reward = 0.0

        # Prime the detectors over the warmup window so their reference levels
        # (prior hourly candles, the 07:00 CST zone, the opening range) exist by
        # the time trading starts. Warmup bars are never tradeable.
        self.signals = SignalBank()
        self.active_signal = None
        self.signal_age = 999
        self.i = 0
        while self.i < max(self._session_idx, self.cfg.lookback):
            self._feed_detectors(self.i)
            self.i += 1

        return self._observe(), {"day": day, "bars": len(bars)}

    def _session_open_index(self, bars: pd.DataFrame) -> int:
        et = bars.index.tz_convert("America/New_York")
        cutoff = pd.Timestamp(f"{et[0].date()} {SESSION_OPEN}", tz="America/New_York")
        after = np.nonzero(et >= cutoff)[0]
        return int(after[0]) if len(after) else self.cfg.lookback

    def _feed_detectors(self, idx: int) -> None:
        """Push one bar through the signal detectors and track the newest setup."""
        bars = self._bars
        ts_utc = bars.index[idx].to_pydatetime()
        ts_cst = bars.index[idx].tz_convert("America/Chicago").to_pydatetime()
        row = bars.iloc[idx]

        fired = self.signals.update(
            ts_utc, ts_cst,
            float(row["open"]), float(row["high"]),
            float(row["low"]), float(row["close"]),
        )
        if fired:
            self.active_signal = fired[0]
            self.signal_age = 0
        elif self.active_signal is not None:
            self.signal_age += 1
            # A setup goes stale if untaken for a while.
            if self.signal_age > self.cfg.signal_ttl:
                self.active_signal = None
                self.signal_age = 999

    def _force_flat_index(self, bars: pd.DataFrame) -> int:
        et = bars.index.tz_convert("America/New_York")
        cutoff = pd.Timestamp(f"{et[0].date()} {FORCE_FLAT}", tz="America/New_York")
        after = np.nonzero(et >= cutoff)[0]
        return int(after[0]) if len(after) else len(bars) - 1

    # ----------------------------------------------------------------- step

    def step(self, action: int):
        assert self._bars is not None, "call reset() first"
        bars = self._bars
        cfg = self.cfg
        reward = 0.0
        info: dict = {}

        # ---- act on the CURRENT bar (decision made with past-only data) ----
        price = float(bars["close"].iloc[self.i])
        atr = float(bars["atr"].iloc[self.i])

        if self.position == 0 and action in (ACTION_LONG, ACTION_SHORT):
            reward += self._try_enter(action, price, atr, info)
        elif self.position != 0 and action == ACTION_CLOSE:
            reward += self._exit(price, "manual", info)

        # ---- advance time; check stops/targets on every intervening bar ----
        end = min(self.i + cfg.decision_interval, len(bars) - 1)
        while self.i < end:
            self.i += 1
            self._feed_detectors(self.i)
            if self.position != 0:
                self.bars_in_trade += 1
                hit = self._check_exit(self.i, info)
                if hit is not None:
                    reward += hit
                    break

        # ---- force flat before the session close (Tradeify: no overnight) ----
        terminated = False
        if self.i >= self._flat_idx:
            if self.position != 0:
                reward += self._exit(
                    float(bars["close"].iloc[self.i]), "force_flat", info
                )
            terminated = True

        truncated = self.i >= len(bars) - 1
        if truncated and self.position != 0:
            reward += self._exit(float(bars["close"].iloc[self.i]), "eod", info)

        # ---- settle the day when the episode ends ----
        if terminated or truncated:
            status = self.account.end_of_day()
            if status == AccountStatus.BLOWN:
                reward -= cfg.blown_penalty
            elif status == AccountStatus.PASSED:
                reward += cfg.pass_bonus
            info["account"] = self.account.summary()
            info["status"] = status.value

        # ---- shaping: discourage idling, penalise sitting near the floor ----
        if self.position == 0 and action == ACTION_HOLD:
            reward -= cfg.idle_penalty

        buf = self.account.buffer_to_floor
        if buf < self.prop_config.trailing_drawdown * 0.25:
            frac = 1.0 - max(buf, 0.0) / (self.prop_config.trailing_drawdown * 0.25)
            reward -= cfg.floor_penalty_weight * frac * 0.01

        self.episode_reward += reward
        return self._observe(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------- execution

    def _try_enter(self, action: int, price: float, atr: float, info: dict) -> float:
        """Open a position if the risk budget allows. Returns reward delta."""
        if not self.account.can_trade():
            return 0.0

        direction = 1 if action == ACTION_LONG else -1

        # Prefer the live setup's own structural stop/target — that geometry is
        # what gave the strategy its measured edge. Fall back to ATR only when the
        # agent trades without a setup on the table.
        sig = self.active_signal
        target_dist = None
        if (self.cfg.use_signal_levels and sig is not None
                and sig.direction == direction):
            stop_dist = max(abs(price - sig.stop), self.cspec["tick_size"] * 2)
            target_dist = max(abs(sig.target - price), self.cspec["tick_size"] * 2)
        else:
            stop_dist = max(atr * self.cfg.stop_atr_mult, self.cspec["tick_size"] * 4)

        risk_per_contract = stop_dist * self.cspec["dollars_per_point"]

        size = self.account.max_size_allowed(risk_per_contract)
        if size <= 0:
            return 0.0                      # setup too expensive — correctly skipped

        slip = self.cfg.slippage_ticks * self.cspec["tick_size"]
        fill = price + direction * slip     # pay the spread/slippage

        if target_dist is None:
            target_dist = stop_dist * (
                self.cfg.target_atr_mult / self.cfg.stop_atr_mult
            )

        self.position = direction * size
        self.entry_price = fill
        self.stop_price = fill - direction * stop_dist
        self.target_price = fill + direction * target_dist
        self.bars_in_trade = 0
        self.episode_trades += 1
        self.active_signal = None        # consume the setup

        info["entered"] = {
            "dir": direction, "size": size, "price": round(fill, 2),
            "stop": round(self.stop_price, 2), "target": round(self.target_price, 2),
        }
        return -self.cfg.trade_cost_penalty

    def _check_exit(self, idx: int, info: dict) -> float | None:
        """
        Check the bar at `idx` for a stop/target hit.
        Pessimistic: if both are inside the bar, the STOP fills.
        """
        bar = self._bars.iloc[idx]
        high, low = float(bar["high"]), float(bar["low"])
        d = 1 if self.position > 0 else -1

        stop_hit = low <= self.stop_price if d == 1 else high >= self.stop_price
        tgt_hit = high >= self.target_price if d == 1 else low <= self.target_price

        if stop_hit:
            return self._exit(self.stop_price, "stop", info)
        if tgt_hit:
            return self._exit(self.target_price, "target", info)
        return None

    def _exit(self, price: float, why: str, info: dict) -> float:
        """Close the position, book PnL to the account, return reward delta."""
        if self.position == 0:
            return 0.0

        d = 1 if self.position > 0 else -1
        size = abs(self.position)
        slip = self.cfg.slippage_ticks * self.cspec["tick_size"]
        fill = price - d * slip if why != "target" else price

        points = (fill - self.entry_price) * d
        gross = points * self.cspec["dollars_per_point"] * size
        fees = self.cspec["commission_rt"] * size
        net = gross - fees

        self.account.apply_trade(net)
        info["exited"] = {
            "why": why, "pnl": round(net, 2), "size": size,
            "points": round(points, 2), "bars": self.bars_in_trade,
        }
        self._reset_position()
        return net / self.cfg.reward_scale

    # ---------------------------------------------------------- observation

    def _observe(self) -> np.ndarray:
        bars = self._bars
        i = self.i
        lb = self.cfg.lookback

        window = bars.iloc[max(0, i - lb): i + 1]
        close = float(bars["close"].iloc[i])
        atr = max(float(bars["atr"].iloc[i]), 1e-6)

        # --- market features, all past-only, all ATR-normalised ---
        def ret(n: int) -> float:
            j = max(0, i - n)
            return (close - float(bars["close"].iloc[j])) / atr

        hi = float(window["high"].max())
        lo = float(window["low"].min())
        rng = max(hi - lo, 1e-6)

        day_slice = bars.iloc[:i + 1]
        day_hi = float(day_slice["high"].max())
        day_lo = float(day_slice["low"].min())
        day_rng = max(day_hi - day_lo, 1e-6)

        session_frac = i / max(len(bars) - 1, 1)
        to_flat = (self._flat_idx - i) / max(self._flat_idx, 1)

        market = [
            ret(5), ret(15), ret(60), ret(300),
            (close - lo) / rng,               # position in recent range
            (close - day_lo) / day_rng,       # position in day range
            (hi - close) / atr,               # distance to recent high
            (close - lo) / atr,               # distance to recent low
            atr / max(close, 1e-6) * 1000.0,  # relative volatility
            float(window["volume"].mean()) / 100.0,
            session_frac,
            to_flat,
        ]

        # --- account / position features ---
        a = self.account
        dd = self.prop_config.trailing_drawdown
        unreal = 0.0
        if self.position != 0:
            d = 1 if self.position > 0 else -1
            unreal = ((close - self.entry_price) * d
                      * self.cspec["dollars_per_point"] * abs(self.position))

        acct = [
            a.buffer_to_floor / dd,                       # 1.0 = full room
            a.buffer_to_target / self.prop_config.profit_target,
            a.daily_pnl / max(self.prop_config.self_daily_stop, 1.0),
            float(self.position) / max(self.prop_config.max_contracts_self, 1),
            unreal / max(self.prop_config.max_risk_per_trade, 1.0),
            float(a.trading_days) / max(self.prop_config.min_trading_days, 1),
        ]

        # --- signal features: what setup is on the table right now ---
        sig = self.active_signal
        if sig is None:
            signal = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        else:
            risk_pts = max(abs(sig.price - sig.stop), 1e-9)
            risk_usd = risk_pts * self.cspec["dollars_per_point"]
            strat_id = {"s1_wick_rejection": 1.0, "s2_orb_retest": 2.0,
                        "s3_zone_session": 3.0}.get(sig.strategy, 0.0)
            signal = [
                1.0,                                    # a setup is live
                float(sig.direction),
                min(sig.rr, 10.0) / 10.0,
                sig.strength,
                risk_usd / max(self.prop_config.max_risk_per_trade, 1.0),
                strat_id / 3.0,
            ]

        obs = np.array(market + acct + signal, dtype=np.float32)
        return np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)

    # -------------------------------------------------------------- render

    def render(self):
        bar = self._bars.iloc[self.i]
        et = self._bars.index[self.i].tz_convert("America/New_York")
        print(
            f"{et:%Y-%m-%d %H:%M:%S} | px {bar['close']:.2f} | "
            f"pos {self.position:+d} | bal ${self.account.balance:,.2f} | "
            f"floor ${self.account.drawdown_floor:,.2f} | "
            f"day pnl ${self.account.daily_pnl:+.2f}"
        )
