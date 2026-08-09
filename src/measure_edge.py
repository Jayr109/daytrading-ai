"""
measure_edge.py

Measures whether each strategy has real expectancy when detected in REAL TIME.

This is the honest test the legacy system never had. Signals are produced by the
streaming detectors in signals_rt.py (past-only, mid-candle), then each one is
resolved by walking forward to whichever came first — its stop or its target.
Walking forward is legitimate here: it scores an already-committed decision, and
nothing about the future is visible to the detector that made it.

Edge = win rate - breakeven win rate. Breakeven = 1 / (1 + R:R). Positive edge
means the setup makes money at that R:R; negative means it bleeds, regardless of
how good the chart looks in hindsight.

Costs are applied to the reported dollar figures so "edge" is edge after friction,
not before it.

Run:
    python src/measure_edge.py
    python src/measure_edge.py --instrument USATEC --days 200
    python src/measure_edge.py --split          # train vs validation vs test
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

_SRC = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SRC)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from prop_rules import CONTRACT_SPECS, PROXY_TO_CONTRACT  # noqa: E402
from signals_rt import SignalBank  # noqa: E402

BAR_DIR = os.path.join(_ROOT, "data", "bars_1s")

# Detectors are primed from the warmup open so their reference levels exist.
# Strategy 3's zone is the 07:00 CST candle — starting at the 09:30 ET session
# open made that level unreachable and the strategy could never fire.
WARMUP_OPEN = "07:30"      # ET
SESSION_OPEN = "09:30"     # ET — trading starts here
SESSION_CLOSE = "16:00"    # ET
FORCE_FLAT = "15:55"       # ET — Tradeify allows no overnight positions


def available_days(instrument: str) -> list[str]:
    d = os.path.join(BAR_DIR, instrument)
    if not os.path.isdir(d):
        return []
    return sorted(f[:-8] for f in os.listdir(d) if f.endswith(".parquet"))


def scan_day(instrument: str, day: str, spec: dict) -> list[dict]:
    """Detect signals across one session and resolve each to a win or a loss."""
    path = os.path.join(BAR_DIR, instrument, f"{day}.parquet")
    bars = pd.read_parquet(path)
    et = bars.tz_convert("America/New_York").between_time(WARMUP_OPEN, SESSION_CLOSE)
    if len(et) < 500:
        return []

    # Continuous 1s grid so gaps forward-fill instead of compressing time.
    full = pd.date_range(et.index[0], et.index[-1], freq="1s")
    et = et.reindex(full).ffill().dropna()

    cst_index = et.index.tz_convert("America/Chicago")
    opens = et["open"].values
    highs = et["high"].values
    lows = et["low"].values
    closes = et["close"].values

    # Trading is only allowed from the session open; warmup only primes detectors.
    session_start = np.searchsorted(
        et.index,
        pd.Timestamp(f"{et.index[0].date()} {SESSION_OPEN}", tz="America/New_York"),
    )
    flat_idx = np.searchsorted(
        et.index,
        pd.Timestamp(f"{et.index[0].date()} {FORCE_FLAT}", tz="America/New_York"),
    )
    flat_idx = min(flat_idx, len(et) - 1)

    bank = SignalBank()
    pending: list[tuple] = []

    for i in range(len(et)):
        fired = bank.update(
            et.index[i].to_pydatetime(), cst_index[i].to_pydatetime(),
            opens[i], highs[i], lows[i], closes[i],
        )
        # Only signals at or after the session open are tradeable.
        if i >= session_start:
            for s in fired:
                pending.append((s, i))

    out = []
    for sig, i in pending:
        result, exit_price, bars_held = None, None, 0
        for j in range(i + 1, flat_idx + 1):
            if sig.direction == 1:
                if lows[j] <= sig.stop:
                    result, exit_price = 0, sig.stop
                elif highs[j] >= sig.target:
                    result, exit_price = 1, sig.target
            else:
                if highs[j] >= sig.stop:
                    result, exit_price = 0, sig.stop
                elif lows[j] <= sig.target:
                    result, exit_price = 1, sig.target
            if result is not None:
                bars_held = j - i
                break

        if result is None:
            # Forced flat at the close — a real outcome, not a discard.
            result = -1
            exit_price = closes[flat_idx]
            bars_held = flat_idx - i

        points = (exit_price - sig.price) * sig.direction
        gross = points * spec["dollars_per_point"]
        net = gross - spec["commission_rt"]

        out.append({
            "day": day,
            "strategy": sig.strategy,
            "direction": sig.direction,
            "rr": sig.rr,
            "risk_usd": abs(sig.price - sig.stop) * spec["dollars_per_point"],
            "result": result,          # 1 target, 0 stop, -1 flat at close
            "points": points,
            "net_usd": net,
            "bars_held": bars_held,
            "strength": sig.strength,
        })
    return out


def summarize(df: pd.DataFrame, label: str) -> None:
    """
    Report REALIZED expectancy, not planned geometry.

    An earlier version derived a breakeven win rate from the MEAN planned R:R.
    That was wrong: a handful of setups with enormous nominal R:R dragged the mean
    far above the typical trade (mean 2.73 vs median ~1.0), so a money-losing
    strategy scored a fat positive "edge". What decides whether a strategy works is
    the realized average win against the realized average loss, and the resulting
    dollars per trade after costs. Those are what this prints.
    """
    print(f"\n  === {label} ===")
    if df.empty:
        print("    no signals")
        return

    hdr = (f"    {'strategy':<20}{'n':>5}{'win%':>7}{'medRR':>7}{'avgWin':>8}"
           f"{'avgLoss':>9}{'W/L':>6}{'$/trade':>9}{'net $':>10}{'verdict':>9}")
    print(hdr)
    print("    " + "-" * (len(hdr) - 4))

    for strat in sorted(df["strategy"].unique()):
        g = df[df["strategy"] == strat]
        resolved = g[g["result"].isin([0, 1])]
        if resolved.empty:
            print(f"    {strat:<20}{len(g):>5}   (none resolved)")
            continue

        wins = g[g["net_usd"] > 0]["net_usd"]
        losses = g[g["net_usd"] < 0]["net_usd"]
        wr = float((resolved["result"] == 1).mean())
        med_rr = float(resolved["rr"].median())
        avg_w = float(wins.mean()) if len(wins) else 0.0
        avg_l = float(losses.mean()) if len(losses) else 0.0
        wl = abs(avg_w / avg_l) if avg_l else float("inf")
        per = float(g["net_usd"].mean())
        net = float(g["net_usd"].sum())
        verdict = "EDGE" if per > 0 else "bleeds"

        print(f"    {strat:<20}{len(g):>5}{wr:>6.1%}{med_rr:>7.2f}{avg_w:>+8.1f}"
              f"{avg_l:>+9.1f}{wl:>6.2f}{per:>+9.2f}{net:>+10.0f}{verdict:>9}")

    tot = float(df["net_usd"].sum())
    per_all = float(df["net_usd"].mean())
    print(f"    {'TOTAL':<20}{len(df):>5}{'':>37}{per_all:>+9.2f}{tot:>+10.0f}")


def main() -> None:
    p = argparse.ArgumentParser(description="Measure real-time strategy edge")
    p.add_argument("--instrument", default="USA500", choices=["USA500", "USATEC"])
    p.add_argument("--days", type=int, default=0, help="0 = all available")
    p.add_argument("--split", action="store_true",
                   help="report train/validation/test separately")
    p.add_argument("--save", default=None, help="write signal-level CSV here")
    args = p.parse_args()

    spec = CONTRACT_SPECS[PROXY_TO_CONTRACT[args.instrument]]
    days = available_days(args.instrument)
    if args.days:
        days = days[:args.days]
    if not days:
        print(f"No data for {args.instrument}.")
        return

    print("=" * 76)
    print(f"  Real-time edge measurement — {args.instrument}")
    print(f"  {len(days)} sessions: {days[0]} -> {days[-1]}")
    print(f"  Costs: ${spec['commission_rt']:.2f} round turn, "
          f"${spec['dollars_per_point']:.2f}/point")
    print("=" * 76)

    rows: list[dict] = []
    for n, day in enumerate(days, 1):
        try:
            rows.extend(scan_day(args.instrument, day, spec))
        except Exception as exc:
            print(f"    warning: {day}: {type(exc).__name__}: {exc}")
        if n % 100 == 0:
            print(f"    scanned {n}/{len(days)} sessions, {len(rows)} signals")

    df = pd.DataFrame(rows)
    if df.empty:
        print("\n  No signals detected.")
        return

    if args.split:
        n = len(days)
        tr_end, val_end = int(n * 0.70), int(n * 0.85)
        train_days = set(days[:tr_end])
        val_days = set(days[tr_end:val_end])
        summarize(df[df["day"].isin(train_days)], "TRAIN (in-sample)")
        summarize(df[df["day"].isin(val_days)], "VALIDATION (out-of-sample)")
        summarize(df[~df["day"].isin(train_days | val_days)], "TEST (held out)")
    else:
        summarize(df, f"ALL {len(days)} SESSIONS")

    print("\n  $/trade is the number that decides everything: expectancy per signal")
    print("  after commission and slippage. Positive = tradeable, negative = bleeds.")
    print("  medRR is the MEDIAN planned reward:risk (the mean is outlier-skewed).")

    if args.save:
        df.to_csv(args.save, index=False)
        print(f"\n  Wrote {len(df)} signals -> {args.save}")


if __name__ == "__main__":
    main()
