"""
build_dataset.py

Bulk-downloads Dukascopy tick history and caches it as daily parquet files.

Resumable: each (instrument, date) is written to its own parquet file, so an
interrupted run picks up where it left off. Re-running skips days already on disk.

Output layout:
    data/ticks/{INSTRUMENT}/{YYYY-MM-DD}.parquet     # raw ticks (ask/bid/mid)
    data/bars_1s/{INSTRUMENT}/{YYYY-MM-DD}.parquet   # 1-second OHLCV

Usage:
    python src/data/build_dataset.py --instrument USA500 --start 2024-01-01 --end 2025-01-01
    python src/data/build_dataset.py --all --start 2024-01-01 --end 2026-07-01
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
_ROOT = os.path.dirname(_SRC)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from dukascopy import INSTRUMENTS, fetch_hour, to_seconds_bars  # noqa: E402

TICK_DIR = os.path.join(_ROOT, "data", "ticks")
BAR_DIR = os.path.join(_ROOT, "data", "bars_1s")


def _day_paths(instrument: str, day: datetime) -> tuple[str, str]:
    ds = day.strftime("%Y-%m-%d")
    return (
        os.path.join(TICK_DIR, instrument, f"{ds}.parquet"),
        os.path.join(BAR_DIR, instrument, f"{ds}.parquet"),
    )


def download_day(instrument: str, day: datetime, overwrite: bool = False) -> int:
    """
    Download one UTC day of ticks for `instrument`, write tick + 1s bar parquet.
    Returns number of ticks written (0 = market closed / already cached).

    The 24 hourly files are fetched in parallel — they're independent HTTP GETs
    and this is ~10x faster than serial.
    """
    tick_path, bar_path = _day_paths(instrument, day)

    if not overwrite and os.path.exists(tick_path):
        return -1  # already cached

    rows = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = [pool.submit(fetch_hour, instrument, day.replace(hour=h))
                   for h in range(24)]
        for fut in futures:
            try:
                rows.extend(fut.result())
            except Exception:
                pass  # a dead hour shouldn't kill the day

    if not rows:
        return 0  # weekend / holiday

    df = pd.DataFrame(rows, columns=["datetime", "ask", "bid", "ask_vol", "bid_vol"])
    df = df.set_index("datetime").sort_index()
    df["mid"] = (df["ask"] + df["bid"]) / 2.0

    os.makedirs(os.path.dirname(tick_path), exist_ok=True)
    os.makedirs(os.path.dirname(bar_path), exist_ok=True)

    df.to_parquet(tick_path, compression="snappy")
    to_seconds_bars(df).to_parquet(bar_path, compression="snappy")

    return len(df)


def build(instrument: str, start: str, end: str, overwrite: bool = False) -> None:
    start_dt = pd.Timestamp(start, tz="UTC").to_pydatetime()
    end_dt = pd.Timestamp(end, tz="UTC").to_pydatetime()

    day = start_dt.replace(hour=0, minute=0, second=0, microsecond=0)
    total_ticks = 0
    n_days = n_cached = n_empty = 0

    print(f"[{instrument}] {start} -> {end}")

    while day < end_dt:
        # Cheap skip: Saturday has no data at all.
        if day.weekday() == 5:
            day += timedelta(days=1)
            continue

        try:
            n = download_day(instrument, day, overwrite=overwrite)
        except Exception as exc:
            print(f"  {day:%Y-%m-%d} ERROR: {exc}")
            day += timedelta(days=1)
            continue

        if n == -1:
            n_cached += 1
        elif n == 0:
            n_empty += 1
        else:
            n_days += 1
            total_ticks += n
            print(f"  {day:%Y-%m-%d}  {n:>9,} ticks   (total {total_ticks:,})")

        day += timedelta(days=1)

    print(f"[{instrument}] DONE: {n_days} days downloaded, {n_cached} cached, "
          f"{n_empty} empty, {total_ticks:,} ticks total")


def main():
    p = argparse.ArgumentParser(description="Bulk Dukascopy tick downloader")
    p.add_argument("--instrument", choices=list(INSTRUMENTS))
    p.add_argument("--all", action="store_true", help="download every instrument")
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    if not args.all and not args.instrument:
        p.error("pass --instrument or --all")

    targets = list(INSTRUMENTS) if args.all else [args.instrument]
    for instr in targets:
        build(instr, args.start, args.end, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
