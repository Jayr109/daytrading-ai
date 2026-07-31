"""
progress.py

Shows how far the Dukascopy bulk download has gotten. Safe to run anytime —
it only reads the filesystem and never touches the running download.

Usage:
    python src/data/progress.py
    python src/data/progress.py --watch      # refresh every 15s
"""

from __future__ import annotations

import argparse
import os
import time
from datetime import datetime, timedelta

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))

TICK_DIR = os.path.join(_ROOT, "data", "ticks")

# The range the current bulk job was launched with.
RANGE_START = "2024-07-01"
RANGE_END = "2026-07-25"
INSTRUMENTS = ["USA500", "USATEC"]


def _expected_days(start: str, end: str) -> int:
    """Weekdays + Sundays in range (Dukascopy has no Saturday data)."""
    d = datetime.fromisoformat(start)
    e = datetime.fromisoformat(end)
    n = 0
    while d < e:
        if d.weekday() != 5:      # skip Saturday
            n += 1
        d += timedelta(days=1)
    return n


def _dir_size_mb(path: str) -> float:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total / (1024 * 1024)


def report() -> None:
    expected = _expected_days(RANGE_START, RANGE_END)
    print("=" * 62)
    print(f"  Dukascopy download progress   ({RANGE_START} -> {RANGE_END})")
    print("=" * 62)

    grand_done = 0
    for instr in INSTRUMENTS:
        d = os.path.join(TICK_DIR, instr)
        files = sorted(f for f in os.listdir(d) if f.endswith(".parquet")) \
            if os.path.isdir(d) else []
        done = len(files)
        grand_done += done
        pct = 100.0 * done / expected if expected else 0.0
        bar = "#" * int(pct / 2.5) + "." * (40 - int(pct / 2.5))
        latest = files[-1].replace(".parquet", "") if files else "—"
        print(f"  {instr:8s} [{bar}] {pct:5.1f}%")
        print(f"           {done:>4}/{expected} days   latest: {latest}")

    total_expected = expected * len(INSTRUMENTS)
    overall = 100.0 * grand_done / total_expected if total_expected else 0.0
    print("-" * 62)
    print(f"  OVERALL  {grand_done}/{total_expected} days  ({overall:.1f}%)")
    print(f"  Disk     {_dir_size_mb(TICK_DIR):,.0f} MB of ticks")
    print("=" * 62)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--watch", action="store_true", help="refresh every 15s")
    args = p.parse_args()

    if not args.watch:
        report()
        return

    try:
        while True:
            os.system("cls" if os.name == "nt" else "clear")
            report()
            print("\n  Ctrl-C to stop watching (download keeps running).")
            time.sleep(15)
    except KeyboardInterrupt:
        print("\nStopped watching. Download continues in the background.")


if __name__ == "__main__":
    main()
