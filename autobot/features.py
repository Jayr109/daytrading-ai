"""Past-only, scale-free features on the [days, 390] minute grid.

Feature value at minute t uses bars 0..t of the day (and earlier days) only. The agent
decides at the close of bar t and is filled at the open of bar t+1, so nothing here can
see the future. tests/test_autobot.py checks this by perturbing future bars.

Prices are expressed in units of recent volatility (ATR), so the same model can read
the CFD proxy and the real futures contract.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from .data import N_MIN, DayGrid

EVENTS_FILE = Path(__file__).parent / "events.csv"
FOMC_MINUTE = 14 * 60 - (9 * 60 + 30)     # 2:00 PM ET statement = minute 270 of the session


@lru_cache(maxsize=1)
def events() -> dict[str, set[str]]:
    """Scheduled release days by type, from autobot/events.csv (official Fed/BLS dates)."""
    out: dict[str, set[str]] = {"FOMC": set(), "CPI": set(), "NFP": set()}
    for line in EVENTS_FILE.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#") or line.startswith("date,"):
            continue
        d, kind = line.split(",")[:2]
        out.setdefault(kind, set()).add(d)
    return out

GROUPS = {
    "momentum": ["r1", "r5", "r15", "r30", "up5", "day_ret"],
    "meanrev": ["dist_twap", "rsi14", "range_pos", "dist_hi", "dist_lo"],
    "levels": ["dist_pdh", "dist_pdl", "dist_pdc", "gap"],
    "orb": ["or_pos", "or_width", "or_state"],
    "vol": ["atr_rel", "bar_rng", "day_rng_rel", "atr_pts_rel"],
    "time": ["tod", "tod_sin", "tod_cos", "dow"],
    # --- added 2026-12: information beyond this contract's own regular-hours bars.
    # New groups must be APPENDED so the column indices of existing agents never change.
    "overnight": ["on_has", "on_range_rel", "on_open_pos", "dist_onh", "dist_onl", "on_ret"],
    "cross": ["x_has", "x_day_ret", "x_rel", "x_r5", "x_r15"],
    "events": ["ev_fomc", "ev_cpi", "ev_nfp", "ev_any", "ev_fomc_clock"],
}
ALL_FEATURES = [f for g in GROUPS.values() for f in g]
OR_MINUTES = 15


def _ema(x: np.ndarray, n: int) -> np.ndarray:
    """Causal EMA along axis 1 (minutes)."""
    a = 2.0 / (n + 1)
    out = np.empty_like(x)
    out[:, 0] = x[:, 0]
    for t in range(1, x.shape[1]):
        out[:, t] = a * x[:, t] + (1 - a) * out[:, t - 1]
    return out


def _shift(x: np.ndarray, k: int) -> np.ndarray:
    """x[:, t-k], first k columns padded with column 0."""
    out = np.empty_like(x)
    out[:, k:] = x[:, :-k]
    out[:, :k] = x[:, :1]
    return out


def compute(g: DayGrid) -> tuple[np.ndarray, np.ndarray]:
    """Returns (features [D, 390, F], atr_points [D, 390])."""
    o, h, l, c = g.o, g.h, g.l, g.c
    D = len(g)
    prev_c = np.concatenate([c[:, :1], c[:, :-1]], axis=1)
    tr = np.maximum(h, prev_c) - np.minimum(l, prev_c)
    tr[:, 0] = h[:, 0] - l[:, 0]
    atr = _ema(tr, 14)
    atr = np.maximum(atr, 1e-6)

    # prior day stats (row d-1), first day falls back to itself
    pdh = np.r_[h[:1].max(1), h[:-1].max(1)][:, None]
    pdl = np.r_[l[:1].min(1), l[:-1].min(1)][:, None]
    pdc = np.r_[c[:1, -1], c[:-1, -1]][:, None]
    prev_rng = np.maximum(pdh - pdl, 1e-6)
    # typical day ATR in points over prior days, used to compare across instruments
    # (day 0 of any grid has no prior day; callers treat it as warm-up and never trade it)
    day_rng = h.max(1) - l.min(1)
    cs = np.r_[0.0, np.cumsum(day_rng)]
    d_idx = np.arange(D)
    k = np.clip(d_idx, 1, 10)
    roll_day_rng = np.where(d_idx > 0, (cs[d_idx] - cs[np.maximum(d_idx - k, 0)]) / k, day_rng[0])
    roll_day_rng = np.maximum(roll_day_rng, 1e-6)[:, None]

    hi = np.maximum.accumulate(h, axis=1)
    lo = np.minimum.accumulate(l, axis=1)
    open_ = o[:, :1]
    typ = (h + l + c) / 3.0
    twap = np.cumsum(typ, axis=1) / np.arange(1, N_MIN + 1)

    f = {}
    for k in (1, 5, 15, 30):
        f[f"r{k}"] = (c - _shift(c, k)) / atr
    up = (c > prev_c).astype(float)
    f["up5"] = (np.cumsum(up, 1) - _shift(np.cumsum(up, 1), 5)) / 5.0
    f["day_ret"] = (c - open_) / prev_rng
    f["dist_twap"] = (c - twap) / atr
    gain = np.maximum(c - prev_c, 0)
    loss = np.maximum(prev_c - c, 0)
    rs = _ema(gain, 14) / np.maximum(_ema(loss, 14), 1e-9)
    f["rsi14"] = 1 - 2 / (1 + rs)  # rsi scaled to [-1, 1]
    f["range_pos"] = (c - lo) / np.maximum(hi - lo, 1e-6) * 2 - 1
    f["dist_hi"] = (hi - c) / atr
    f["dist_lo"] = (c - lo) / atr
    f["dist_pdh"] = (c - pdh) / prev_rng
    f["dist_pdl"] = (c - pdl) / prev_rng
    f["dist_pdc"] = (c - pdc) / prev_rng
    f["gap"] = np.broadcast_to((open_ - pdc) / prev_rng, c.shape).copy()

    or_hi = np.maximum.accumulate(h, axis=1)
    or_lo = np.minimum.accumulate(l, axis=1)
    or_hi[:, OR_MINUTES:] = or_hi[:, OR_MINUTES - 1:OR_MINUTES]
    or_lo[:, OR_MINUTES:] = or_lo[:, OR_MINUTES - 1:OR_MINUTES]
    or_w = np.maximum(or_hi - or_lo, 1e-6)
    formed = (np.arange(N_MIN) >= OR_MINUTES - 1)[None, :]
    f["or_pos"] = np.where(formed, (c - or_lo) / or_w * 2 - 1, 0.0)
    f["or_width"] = np.where(formed, or_w / roll_day_rng, 0.0)
    f["or_state"] = np.where(formed, np.sign(c - or_hi) + np.sign(c - or_lo), 0.0) / 2

    f["atr_rel"] = atr / np.maximum(np.cumsum(atr, 1) / np.arange(1, N_MIN + 1), 1e-6)
    f["bar_rng"] = (h - l) / atr
    f["day_rng_rel"] = (hi - lo) / roll_day_rng
    f["atr_pts_rel"] = atr / roll_day_rng * 100

    t = np.broadcast_to(np.arange(N_MIN) / N_MIN, c.shape)
    f["tod"] = t.copy()
    f["tod_sin"] = np.sin(2 * np.pi * t)
    f["tod_cos"] = np.cos(2 * np.pi * t)
    dows = np.array([np.datetime64(d, "D").astype("datetime64[D]").view("int64") for d in g.days])
    f["dow"] = np.broadcast_to((((dows + 3) % 7) / 4.0)[:, None], c.shape).copy()

    # ---------------- overnight session (known before 9:30, so never lookahead)
    on = getattr(g, "on", None)
    if on:
        onh, onl = on["on_high"][:, None], on["on_low"][:, None]
        ono, onc = on["on_open"][:, None], on["on_close"][:, None]
        has = np.isfinite(onh) & np.isfinite(onl)
        f["on_has"] = np.broadcast_to(has, c.shape).astype(float)
        on_w = np.maximum(onh - onl, 1e-6)
        f["on_range_rel"] = np.broadcast_to((onh - onl) / prev_rng, c.shape).copy()
        f["on_open_pos"] = np.broadcast_to((open_ - onl) / on_w * 2 - 1, c.shape).copy()
        f["dist_onh"] = (c - onh) / prev_rng
        f["dist_onl"] = (c - onl) / prev_rng
        f["on_ret"] = np.broadcast_to((onc - ono) / prev_rng, c.shape).copy()
        for k in GROUPS["overnight"]:
            f[k] = np.where(np.broadcast_to(has, c.shape), f[k], 0.0)
    else:
        for k in GROUPS["overnight"]:
            f[k] = np.zeros(c.shape)

    # ---------------- the other index, minute-aligned (bars 0..t only)
    oth = getattr(g, "other", None)
    if oth:
        oc, oh, ol = oth["c"], oth["h"], oth["l"]
        has = np.isfinite(oc).all(axis=1, keepdims=True)
        oc_f = np.where(np.isfinite(oc), oc, 0.0)
        oprev = np.concatenate([oc_f[:, :1], oc_f[:, :-1]], axis=1)
        otr = np.maximum(np.nan_to_num(oh), oprev) - np.minimum(np.nan_to_num(ol), oprev)
        otr[:, 0] = np.nan_to_num(oh[:, 0] - ol[:, 0])
        oatr = np.maximum(_ema(otr, 14), 1e-6)
        orng = np.nan_to_num(oh.max(1) - ol.min(1))
        o_prev_rng = np.maximum(np.r_[orng[:1], orng[:-1]], 1e-6)[:, None]
        o_open = oc_f[:, :1] if "o" not in oth else np.nan_to_num(oth["o"][:, :1])
        f["x_has"] = np.broadcast_to(has, c.shape).astype(float)
        f["x_day_ret"] = (oc_f - o_open) / o_prev_rng
        f["x_rel"] = f["day_ret"] - f["x_day_ret"]
        f["x_r5"] = (oc_f - _shift(oc_f, 5)) / oatr
        f["x_r15"] = (oc_f - _shift(oc_f, 15)) / oatr
        for k in GROUPS["cross"]:
            f[k] = np.where(np.broadcast_to(has, c.shape), f[k], 0.0)
    else:
        for k in GROUPS["cross"]:
            f[k] = np.zeros(c.shape)

    # ---------------- scheduled news (dates are published in advance)
    ev = events()
    fomc = np.array([d in ev["FOMC"] for d in map(str, g.days)], float)[:, None]
    cpi = np.array([d in ev["CPI"] for d in map(str, g.days)], float)[:, None]
    nfp = np.array([d in ev["NFP"] for d in map(str, g.days)], float)[:, None]
    f["ev_fomc"] = np.broadcast_to(fomc, c.shape).copy()
    f["ev_cpi"] = np.broadcast_to(cpi, c.shape).copy()
    f["ev_nfp"] = np.broadcast_to(nfp, c.shape).copy()
    f["ev_any"] = np.maximum(np.maximum(f["ev_fomc"], f["ev_cpi"]), f["ev_nfp"])
    # minutes to (negative) or since (positive) the 2:00 PM Fed statement, on Fed days only
    clock = (np.arange(N_MIN) - FOMC_MINUTE) / 60.0
    f["ev_fomc_clock"] = fomc * np.broadcast_to(clock, c.shape)

    X = np.stack([np.clip(np.nan_to_num(f[name]), -20, 20) for name in ALL_FEATURES], axis=-1)
    return X.astype(np.float32), atr


def columns(groups: list[str]) -> list[int]:
    names = [n for g in groups for n in GROUPS[g]]
    return [ALL_FEATURES.index(n) for n in names]
