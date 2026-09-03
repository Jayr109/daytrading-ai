"""
pull_futures.py

Batch-extracts every symbol/timeframe the strategies need from TradingView Desktop,
verifying each series before it is saved.

What the strategies require:
    strategy 1 (wick rejection)  -> 1H,  MES + MNQ
    strategy 2 (ORB retest)      -> 15M + 5M, MNQ
    strategy 3 (zone session)    -> 15M + 5M, MES
    1M everywhere                -> finest intrabar detail TradingView will serve

Expect SHORTER history at finer timeframes: TradingView caps how far back it will
serve, and that cap is in bars, not days. ~15k bars is ~950 days at 1H but only
~10 days at 1M. That tradeoff is reported per series so it is never a surprise.

Prerequisite: TradingView Desktop running with --remote-debugging-port=9222
(see launch_tradingview.ps1).

Run:
    python src/data/pull_futures.py
    python src/data/pull_futures.py --only MNQ1 --timeframes 5 15
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from tv_cdp import OUT_DIR, TF_NAMES, TVChart, verify  # noqa: E402

SYMBOLS = {
    "MES1": "CME_MINI:MES1!",     # Micro E-mini S&P 500
    "MNQ1": "CME_MINI:MNQ1!",     # Micro E-mini Nasdaq 100
}

# Coarse first: the coarse pulls are the ones with deep history, and if the
# session dies partway we would rather have those on disk.
TIMEFRAMES = ["60", "15", "5", "1"]

TARGET_BARS = 20000        # ask for more than TradingView will give; it stops at its cap


def pull_one(tv: TVChart, short: str, symbol: str, resolution: str) -> dict:
    tf_name = TF_NAMES.get(resolution, resolution)
    label = f"{short} @ {tf_name}"
    print(f"\n{'=' * 70}\n  {label}\n{'=' * 70}")

    try:
        st = tv.set_symbol(symbol, resolution)
        print(f"  chart ready: {st['bars']:,} bars initially")

        tv.load_history(TARGET_BARS)
        df = tv.read_bars()

        # Prove the timeframe actually switched before trusting the series.
        tv.assert_resolution(df, resolution)

        if not verify(df, label):
            return {"label": label, "ok": False, "rows": len(df), "reason": "verify failed"}

        os.makedirs(OUT_DIR, exist_ok=True)
        path = os.path.join(OUT_DIR, f"{short}_{tf_name}.parquet")
        df.to_parquet(path)
        days = (df.index[-1] - df.index[0]).days
        print(f"    saved -> data/futures/{short}_{tf_name}.parquet")
        return {
            "label": label, "ok": True, "rows": len(df), "days": days,
            "start": df.index[0], "end": df.index[-1],
            "med_vol": float(df.volume.median()),
        }

    except Exception as exc:
        print(f"  ERROR: {type(exc).__name__}: {exc}")
        traceback.print_exc(limit=2)
        return {"label": label, "ok": False, "rows": 0, "reason": str(exc)[:80]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--only", default=None, help="restrict to one symbol, e.g. MES1")
    p.add_argument("--timeframes", nargs="*", default=None)
    args = p.parse_args()

    symbols = ({args.only: SYMBOLS[args.only]} if args.only else SYMBOLS)
    timeframes = args.timeframes or TIMEFRAMES

    print("=" * 70)
    print("  Pulling real CME futures bars (with real volume) from TradingView")
    print(f"  symbols   : {', '.join(symbols)}")
    print(f"  timeframes: {', '.join(TF_NAMES.get(t, t) for t in timeframes)}")
    print("=" * 70)

    results = []
    tv = TVChart()
    try:
        for short, symbol in symbols.items():
            for tf in timeframes:
                results.append(pull_one(tv, short, symbol, tf))
                time.sleep(1.0)          # be gentle with their data servers
    finally:
        tv.close()

    print("\n" + "=" * 70)
    print("  SUMMARY")
    print("=" * 70)
    print(f"  {'series':<16}{'status':<8}{'bars':>9}{'days':>7}{'med vol':>10}  range")
    print("  " + "-" * 66)
    for r in results:
        if r["ok"]:
            print(f"  {r['label']:<16}{'OK':<8}{r['rows']:>9,}{r['days']:>7}"
                  f"{r['med_vol']:>10,.0f}  {r['start']:%Y-%m-%d} -> {r['end']:%Y-%m-%d}")
        else:
            print(f"  {r['label']:<16}{'FAIL':<8}{r['rows']:>9,}   {r.get('reason', '')}")

    n_ok = sum(1 for r in results if r["ok"])
    print(f"\n  {n_ok}/{len(results)} series saved to data/futures/")


if __name__ == "__main__":
    main()
