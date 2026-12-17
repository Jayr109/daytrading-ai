"""Bracket-trade outcome engine with pessimistic fills.

For every decision minute t and both directions it answers: if we entered at the open
of bar t+1 with a stop of S points and a target of rr*S points, held at most H bars, and
flattened by 15:55 ET, what would we have made per contract after costs?

Fill rules (all pessimistic):
  * entry at next bar open plus one tick of slippage
  * if one bar touches both stop and target, the stop fills first
  * targets need a trade-through by one tick, stops fill one tick worse
  * a bar that opens beyond the stop fills at that open, minus slippage
  * time exits and the 15:55 flat are market orders at the bar close minus slippage
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .config import CONTRACTS, FLAT_BY_MIN, LAST_ENTRY_MIN, RTH_OPEN_MIN, SLIPPAGE_TICKS
from .data import DayGrid

LAST_T = LAST_ENTRY_MIN - RTH_OPEN_MIN - 1   # last decision minute (fill at LAST_T+1)
FLAT_BAR = FLAT_BY_MIN - RTH_OPEN_MIN - 1    # last bar we may hold through; exit at its close
N_T = LAST_T + 1
MIN_STOP_PTS = {"MES": 1.5, "MNQ": 6.0}


@dataclass
class Outcomes:
    """Per-contract results, arrays of shape [days, N_T], one set per direction."""
    pnl: dict          # {+1: $, -1: $}
    risk: np.ndarray   # $ lost at the stop, incl. costs (same both directions)
    exit_t: dict       # bar index of exit
    instant: dict      # True when the exit came inside the entry bar (microscalp risk)


def bracket_outcomes(g: DayGrid, atr: np.ndarray, stop_atr: float, rr: float, hold: int,
                     chunk: int = 48) -> Outcomes:
    spec = CONTRACTS[g.symbol]
    tick = spec.tick
    slip = SLIPPAGE_TICKS * tick
    dpp = spec.dollars_per_point
    comm = spec.commission_rt
    D = len(g)
    H = int(hold)
    t_idx = np.arange(N_T)

    stop_pts = np.maximum(stop_atr * atr[:, :N_T], MIN_STOP_PTS[g.symbol])
    stop_pts = np.ceil(stop_pts / tick) * tick
    tgt_pts = np.ceil(rr * stop_pts / tick) * tick
    risk = (stop_pts + 2 * slip) * dpp + comm

    pnl = {1: np.zeros((D, N_T)), -1: np.zeros((D, N_T))}
    ex = {1: np.zeros((D, N_T), np.int16), -1: np.zeros((D, N_T), np.int16)}
    inst = {1: np.zeros((D, N_T), bool), -1: np.zeros((D, N_T), bool)}

    # bars t+1 .. t+H, padded so every window exists
    pad = lambda a: np.concatenate([a, np.repeat(a[:, -1:], H + 1, axis=1)], axis=1)
    j = np.arange(H)
    allowed = (t_idx[:, None] + 1 + j[None, :]) <= FLAT_BAR          # [N_T, H]
    j_last = np.minimum(H - 1, FLAT_BAR - 1 - t_idx)                  # [N_T]

    for s in range(0, D, chunk):
        sl = slice(s, min(s + chunk, D))
        o, h, l, c = (pad(a[sl]) for a in (g.o, g.h, g.l, g.c))
        wo = sliding_window_view(o[:, 1:], H, axis=1)[:, :N_T]       # [d, N_T, H]
        wh = sliding_window_view(h[:, 1:], H, axis=1)[:, :N_T]
        wl = sliding_window_view(l[:, 1:], H, axis=1)[:, :N_T]
        wc = sliding_window_view(c[:, 1:], H, axis=1)[:, :N_T]
        S = stop_pts[sl][..., None]
        T = tgt_pts[sl][..., None]
        entry_open = o[:, 1:N_T + 1]
        last_close = np.take_along_axis(wc, j_last[None, :, None].repeat(wc.shape[0], 0), axis=2)[..., 0]
        for d in (1, -1):
            E = (entry_open + d * slip)[..., None]
            stop_lvl = E - d * S
            tgt_lvl = E + d * T
            if d == 1:
                hit_s = (wl <= stop_lvl) & allowed
                hit_t = (wh >= tgt_lvl + tick) & allowed
            else:
                hit_s = (wh >= stop_lvl) & allowed
                hit_t = (wl <= tgt_lvl - tick) & allowed
            big = H + 10
            js = np.where(hit_s.any(-1), hit_s.argmax(-1), big)
            jt = np.where(hit_t.any(-1), hit_t.argmax(-1), big)
            stopped = (js <= jt) & (js < big)
            targeted = (jt < js) & (jt < big)
            # stop fill: worse of stop level and that bar's open (gap through)
            js_c = np.minimum(js, H - 1)[..., None]
            bar_open = np.take_along_axis(wo, js_c, axis=2)[..., 0]
            sl_lvl = stop_lvl[..., 0]
            gap_fill = np.where(d == 1, np.minimum(sl_lvl, bar_open), np.maximum(sl_lvl, bar_open))
            gap_fill = np.where(js == 0, sl_lvl, gap_fill)    # entry bar opens at our entry
            stop_px = gap_fill - d * slip
            tgt_px = tgt_lvl[..., 0]
            time_px = last_close - d * slip
            exit_px = np.where(stopped, stop_px, np.where(targeted, tgt_px, time_px))
            pts = d * (exit_px - E[..., 0])
            pnl[d][sl] = pts * dpp - comm
            jx = np.where(stopped, js, np.where(targeted, jt, j_last[None, :]))
            ex[d][sl] = (t_idx[None, :] + 1 + jx).astype(np.int16)
            inst[d][sl] = jx == 0
    return Outcomes(pnl=pnl, risk=risk, exit_t=ex, instant=inst)
