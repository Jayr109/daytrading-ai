"""
signals_rt.py

Real-time (no-lookahead) reimplementation of the three strategies.

THE PROBLEM THIS SOLVES
-----------------------
The legacy features.py decided at bar close using values only knowable once the
candle was finished — `close_pct_body` (where it closed inside the prior body) and
`wick_penetration` (how deep the wick went). Both require the completed candle. It
learned "was that a good entry, in hindsight" — easy on a chart, impossible live.

Jay put it exactly right: "it is easy to see a candle happen and say that you should
enter at this time during that candle, but it's hard in real time."

THE FIX
-------
Every reference level comes from a COMPLETED prior bar. Every trigger is evaluated
against the CURRENT price inside a still-forming bar. A signal fires the moment
price wicks through a level and starts recovering — while the outcome is still
unknown, which is the only honest way to trade it.

State is updated incrementally, one bar at a time, so the detector cannot peek
forward even by accident.

    det = WickRejectionDetector(timeframe_s=3600)
    for ts, bar in stream:
        sig = det.update(ts, bar)      # None, or a Signal
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

# Session windows (CST), matching the legacy strategy definitions.
US_OPEN_MIN = 8 * 60 + 30      # 08:30 CST
US_CLOSE_MIN = 15 * 60         # 15:00 CST


@dataclass
class Signal:
    """A trade setup detected in real time."""

    strategy: str
    direction: int              # 1 long, -1 short
    price: float                # price at detection
    level: float                # the level being rejected/retested
    stop: float
    target: float
    strength: float             # 0..1 confidence-ish score from setup geometry
    features: dict = field(default_factory=dict)

    @property
    def risk(self) -> float:
        return abs(self.price - self.stop)

    @property
    def reward(self) -> float:
        return abs(self.target - self.price)

    @property
    def rr(self) -> float:
        return self.reward / self.risk if self.risk > 0 else 0.0


@dataclass
class Candle:
    """An aggregating candle. `closed` flips once its window elapses."""

    start: datetime
    open: float
    high: float
    low: float
    close: float
    closed: bool = False

    def update(self, price: float, high: float, low: float) -> None:
        self.high = max(self.high, high)
        self.low = min(self.low, low)
        self.close = price

    @property
    def direction(self) -> int:
        if self.close > self.open:
            return 1
        if self.close < self.open:
            return -1
        return 0

    @property
    def body_top(self) -> float:
        return max(self.open, self.close)

    @property
    def body_bottom(self) -> float:
        return min(self.open, self.close)

    @property
    def body_size(self) -> float:
        return self.body_top - self.body_bottom

    @property
    def range(self) -> float:
        return self.high - self.low


class _Aggregator:
    """Builds fixed-interval candles from a 1-second bar stream."""

    def __init__(self, timeframe_s: int):
        self.tf = timeframe_s
        self.current: Candle | None = None
        self.previous: Candle | None = None

    def update(self, ts: datetime, o: float, h: float, l: float, c: float) -> bool:
        """Feed one bar. Returns True if a candle just CLOSED on this update."""
        bucket = int(ts.timestamp()) // self.tf * self.tf
        closed = False

        if self.current is None:
            self.current = Candle(ts, o, h, l, c)
            self.current._bucket = bucket           # type: ignore[attr-defined]
            return False

        if bucket != getattr(self.current, "_bucket", bucket):
            self.current.closed = True
            self.previous = self.current
            closed = True
            self.current = Candle(ts, o, h, l, c)
            self.current._bucket = bucket           # type: ignore[attr-defined]
        else:
            self.current.update(c, h, l)

        return closed


# ---------------------------------------------------------------------------
# Strategy 1 — Wick Rejection, real time
# ---------------------------------------------------------------------------

class WickRejectionDetector:
    """
    Legacy logic (hindsight):
        prior candle bearish, current candle wicks below prior low AND CLOSES
        inside the prior body -> long.

    Real-time logic (this class):
        prior candle bearish (COMPLETE — known, no lookahead),
        current forming candle has traded below prior low (the wick happened),
        and price has now RECOVERED back inside the prior body.
        Fire immediately, mid-candle, outcome unknown.

    One signal per candle per direction, so a chopping price doesn't spam.
    """

    name = "s1_wick_rejection"

    def __init__(self, timeframe_s: int = 3600, min_penetration: float = 0.05):
        self.agg = _Aggregator(timeframe_s)
        self.min_penetration = min_penetration
        self._fired_bucket: int | None = None
        self._wicked_below = False
        self._wicked_above = False

    def update(self, ts: datetime, o: float, h: float, l: float,
               c: float) -> Signal | None:
        closed = self.agg.update(ts, o, h, l, c)
        cur, prev = self.agg.current, self.agg.previous

        if closed:                       # new candle -> reset per-candle state
            self._wicked_below = self._wicked_above = False

        if cur is None or prev is None or prev.body_size <= 0:
            return None

        bucket = getattr(cur, "_bucket", None)
        if bucket == self._fired_bucket:
            return None                  # already signalled this candle

        # --- LONG: bearish prior, wick below prior low, price back in body ---
        if prev.direction == -1:
            if cur.low < prev.low:
                self._wicked_below = True

            penetration = (prev.low - cur.low) / prev.body_size
            recovered = prev.body_bottom <= c <= prev.body_top

            if (self._wicked_below and recovered
                    and penetration >= self.min_penetration):
                stop = cur.low
                target = prev.body_top
                if target > c > stop:
                    self._fired_bucket = bucket
                    return Signal(
                        strategy=self.name, direction=1, price=c,
                        level=prev.low, stop=stop, target=target,
                        strength=min(penetration, 1.0),
                        features={
                            "penetration": penetration,
                            "prior_body": prev.body_size,
                            "prior_range": prev.range,
                            "recovery_pct": ((c - prev.body_bottom)
                                             / max(prev.body_size, 1e-9)),
                        },
                    )

        # --- SHORT: bullish prior, wick above prior high, price back in body ---
        if prev.direction == 1:
            if cur.high > prev.high:
                self._wicked_above = True

            penetration = (cur.high - prev.high) / prev.body_size
            recovered = prev.body_bottom <= c <= prev.body_top

            if (self._wicked_above and recovered
                    and penetration >= self.min_penetration):
                stop = cur.high
                target = prev.body_bottom
                if stop > c > target:
                    self._fired_bucket = bucket
                    return Signal(
                        strategy=self.name, direction=-1, price=c,
                        level=prev.high, stop=stop, target=target,
                        strength=min(penetration, 1.0),
                        features={
                            "penetration": penetration,
                            "prior_body": prev.body_size,
                            "prior_range": prev.range,
                            "recovery_pct": ((prev.body_top - c)
                                             / max(prev.body_size, 1e-9)),
                        },
                    )

        return None


# ---------------------------------------------------------------------------
# Strategy 2 — Opening Range Breakout Retest, real time
# ---------------------------------------------------------------------------

class ORBRetestDetector:
    """
    Opening range = the first 15M candle of the US session (08:30 CST). It is
    COMPLETE before any signal can fire, so the level is legitimately known.

    Breakout  = price trades beyond the OR.
    Retest    = price returns to the OR boundary.
    Entry     = fires on the retest touch, in real time, before we know if it holds.
    """

    name = "s2_orb_retest"

    def __init__(self, or_minutes: int = 15, target_rr: float = 2.0):
        self.or_minutes = or_minutes
        self.target_rr = target_rr
        self._reset_day()

    def _reset_day(self) -> None:
        self.day = None
        self.or_high = self.or_low = None
        self.or_complete = False
        self.breakout_dir = 0
        self.extreme = None          # furthest point reached after breakout
        self.fired = False

    def update(self, ts_cst: datetime, o: float, h: float, l: float,
               c: float) -> Signal | None:
        day = ts_cst.date()
        if day != self.day:
            self._reset_day()
            self.day = day

        minutes = ts_cst.hour * 60 + ts_cst.minute
        or_end = US_OPEN_MIN + self.or_minutes

        if minutes < US_OPEN_MIN or minutes >= US_CLOSE_MIN:
            return None

        # --- build the opening range ---
        if minutes < or_end:
            self.or_high = h if self.or_high is None else max(self.or_high, h)
            self.or_low = l if self.or_low is None else min(self.or_low, l)
            return None

        if self.or_high is None or self.or_low is None:
            return None
        self.or_complete = True

        or_size = self.or_high - self.or_low
        if or_size <= 0 or self.fired:
            return None

        # --- detect breakout ---
        if self.breakout_dir == 0:
            if c > self.or_high:
                self.breakout_dir = 1
                self.extreme = h
            elif c < self.or_low:
                self.breakout_dir = -1
                self.extreme = l
            return None

        # --- track extension, then wait for the retest ---
        if self.breakout_dir == 1:
            self.extreme = max(self.extreme, h)
            extension = (self.extreme - self.or_high) / or_size
            if l <= self.or_high and extension >= 0.25:
                stop = self.or_low
                risk = c - stop
                if risk > 0:
                    self.fired = True
                    return Signal(
                        strategy=self.name, direction=1, price=c,
                        level=self.or_high, stop=stop,
                        target=c + risk * self.target_rr,
                        strength=min(extension, 1.0),
                        features={"or_size": or_size, "extension": extension},
                    )
        else:
            self.extreme = min(self.extreme, l)
            extension = (self.or_low - self.extreme) / or_size
            if h >= self.or_low and extension >= 0.25:
                stop = self.or_high
                risk = stop - c
                if risk > 0:
                    self.fired = True
                    return Signal(
                        strategy=self.name, direction=-1, price=c,
                        level=self.or_low, stop=stop,
                        target=c - risk * self.target_rr,
                        strength=min(extension, 1.0),
                        features={"or_size": or_size, "extension": extension},
                    )
        return None


# ---------------------------------------------------------------------------
# Strategy 3 — 7AM Zone + Session Levels, real time
# ---------------------------------------------------------------------------

class ZoneSessionDetector:
    """
    Zone = the 07:00-07:15 CST 15M candle, complete before the 08:30 session opens.
    Breakout must clear the zone by `min_breakout_pts`; entry fires on the retest
    back to the zone edge, in real time.
    """

    name = "s3_zone_session"

    def __init__(self, min_breakout_pts: float = 5.0, target_rr: float = 2.0,
                 max_stop_pts: float = 12.0):
        self.min_breakout = min_breakout_pts
        self.target_rr = target_rr
        self.max_stop = max_stop_pts
        self._reset_day()

    def _reset_day(self) -> None:
        self.day = None
        self.zone_high = self.zone_low = None
        self.breakout_dir = 0
        self.fired = False

    def update(self, ts_cst: datetime, o: float, h: float, l: float,
               c: float) -> Signal | None:
        day = ts_cst.date()
        if day != self.day:
            self._reset_day()
            self.day = day

        minutes = ts_cst.hour * 60 + ts_cst.minute

        # --- build the 07:00-07:15 zone ---
        if 7 * 60 <= minutes < 7 * 60 + 15:
            self.zone_high = h if self.zone_high is None else max(self.zone_high, h)
            self.zone_low = l if self.zone_low is None else min(self.zone_low, l)
            return None

        if (self.zone_high is None or self.zone_low is None
                or minutes < US_OPEN_MIN or minutes >= US_CLOSE_MIN
                or self.fired):
            return None

        zone_size = self.zone_high - self.zone_low
        if zone_size <= 0:
            return None

        # --- confirmed breakout ---
        if self.breakout_dir == 0:
            if c > self.zone_high + self.min_breakout:
                self.breakout_dir = 1
            elif c < self.zone_low - self.min_breakout:
                self.breakout_dir = -1
            return None

        # --- retest entry ---
        if self.breakout_dir == 1 and l <= self.zone_high:
            stop = max(self.zone_high - self.max_stop,
                       self.zone_high - max(zone_size, 5.0))
            risk = c - stop
            if 0 < risk <= self.max_stop:
                self.fired = True
                return Signal(
                    strategy=self.name, direction=1, price=c,
                    level=self.zone_high, stop=stop,
                    target=c + risk * self.target_rr,
                    strength=min(zone_size / 20.0, 1.0),
                    features={"zone_size": zone_size},
                )

        if self.breakout_dir == -1 and h >= self.zone_low:
            stop = min(self.zone_low + self.max_stop,
                       self.zone_low + max(zone_size, 5.0))
            risk = stop - c
            if 0 < risk <= self.max_stop:
                self.fired = True
                return Signal(
                    strategy=self.name, direction=-1, price=c,
                    level=self.zone_low, stop=stop,
                    target=c - risk * self.target_rr,
                    strength=min(zone_size / 20.0, 1.0),
                    features={"zone_size": zone_size},
                )
        return None


# ---------------------------------------------------------------------------
# Combined
# ---------------------------------------------------------------------------

class SignalBank:
    """Runs all three detectors over one bar stream."""

    def __init__(self, wick_timeframe_s: int = 3600):
        self.s1 = WickRejectionDetector(timeframe_s=wick_timeframe_s)
        self.s2 = ORBRetestDetector()
        self.s3 = ZoneSessionDetector()
        self.last: Signal | None = None
        self.bars_since_signal = 9999

    def update(self, ts_utc: datetime, ts_cst: datetime,
               o: float, h: float, l: float, c: float) -> list[Signal]:
        out = []
        for sig in (
            self.s1.update(ts_utc, o, h, l, c),
            self.s2.update(ts_cst, o, h, l, c),
            self.s3.update(ts_cst, o, h, l, c),
        ):
            if sig is not None:
                out.append(sig)

        if out:
            self.last = out[0]
            self.bars_since_signal = 0
        else:
            self.bars_since_signal += 1
        return out
