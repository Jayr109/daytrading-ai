"""Extend research history back in time from Dukascopy's free index feed.

More history is the most direct way to give the agents more to learn from and to make
validation harder to pass by luck. Only the US session hours are fetched (13:00-21:00 UTC
covers 9:30-16:00 ET in both summer and winter), turned straight into 1-minute bars and
stored per day under <state>/history/<SYMBOL>/. Resumable; days already stored are skipped.

    python -m autobot.history --start 2016-01-01 --end 2024-01-01
"""

from __future__ import annotations

import argparse
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from .config import CONTRACTS, ROOT, STATE
from .data import _to_rth_minutes

sys.path.insert(0, str(ROOT / "src" / "data"))
from dukascopy import fetch_hour  # noqa: E402

log = logging.getLogger("autobot.history")
HIST = STATE / "history"
HOURS_UTC = range(13, 21)


def _day(symbol: str, d: date) -> int:
    out = HIST / symbol
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{d.isoformat()}.parquet"
    if path.exists():
        return -1
    instr = CONTRACTS[symbol].proxy
    rows = []
    for h in HOURS_UTC:
        rows.extend(fetch_hour(instr, datetime(d.year, d.month, d.day, h, tzinfo=timezone.utc)))
    if rows:
        t = pd.DataFrame(rows, columns=["ts", "ask", "bid", "av", "bv"]).set_index("ts")
        mid = (t["ask"] + t["bid"]) / 2
        m = mid.resample("1min").ohlc().dropna()
        bars = _to_rth_minutes(m)
    else:
        bars = pd.DataFrame(columns=["day", "minute", "open", "high", "low", "close"])
    bars.to_parquet(path, index=False)   # an empty file marks a closed day, so it is not refetched
    return len(bars)


def download(start: str, end: str, symbols=("MES", "MNQ"), workers: int = 8) -> dict:
    days = [d.date() for d in pd.bdate_range(start, end, inclusive="left")]
    done = {}
    for sym in symbols:
        with ThreadPoolExecutor(workers) as ex:
            res = list(ex.map(lambda d: _safe(sym, d), days))
        done[sym] = {"days": len(days), "new": sum(r > 0 for r in res),
                     "skipped": sum(r == -1 for r in res), "failed": sum(r == -2 for r in res)}
        log.info("%s %s", sym, done[sym])
    return done


def _safe(sym, d):
    try:
        n = _day(sym, d)
        if n > 0 and d.day == 1:
            log.info("%s %s: %d bars", sym, d, n)
        return n
    except Exception as exc:        # network hiccup: leave the day for the next run
        log.warning("%s %s failed: %s", sym, d, exc)
        return -2


def backfill_some(max_days: int = 400, earliest: str = "2016-01-01") -> dict:
    """Fill missing days a batch at a time: first any gap between the 1-second history and
    the first real futures day (newest first), then older history back to `earliest`.
    Stops early when the feed is down (several failures in a row), so it is safe to call daily."""
    from .data import load_real
    out = {}
    for sym in CONTRACTS:
        have = set(p.stem for p in (HIST / sym).glob("*.parquet")) if (HIST / sym).exists() else set()
        try:
            base = pd.read_parquet(STATE / "bars" / f"{sym}_proxy_1s.parquet", columns=["day"])["day"]
            have |= set(base.unique())
            first_proxy, last_proxy = str(base.min()), str(base.max())
        except Exception:
            first_proxy, last_proxy = "2024-01-01", "2024-01-01"
        real = load_real(sym)
        first_real = str(real["day"].min()) if len(real) else last_proxy
        gap = pd.bdate_range(last_proxy, first_real, inclusive="neither")[::-1]
        older = pd.bdate_range(earliest, first_proxy, inclusive="left")[::-1]
        todo = [d.date() for d in list(gap) + list(older) if d.date().isoformat() not in have][:max_days]
        fails = new = 0
        for d in todo:
            r = _safe(sym, d)
            if r == -2:
                fails += 1
                if fails >= 5:
                    break
                continue
            fails = 0
            new += r > 0
        out[sym] = {"tried": len(todo), "new_days": new, "feed_down": fails >= 5,
                    "stored": len(list((HIST / sym).glob("*.parquet"))) if (HIST / sym).exists() else 0}
    return out


EPOCH = STATE / "history_epoch.json"
MIN_BATCH_DAYS = 60          # switch research to the bigger dataset only in big steps


def _stored_days(symbol: str) -> list[str]:
    """Days downloaded with real bars (empty holiday markers excluded)."""
    out = []
    for f in sorted((HIST / symbol).glob("*.parquet")):
        if f.stat().st_size > 4000:          # an empty marker file is ~3 KB
            out.append(f.stem)
    return out


def accepted(symbol: str) -> set[str]:
    import json
    try:
        return set(json.loads(EPOCH.read_text()).get(symbol, []))
    except Exception:
        return set()


def maybe_advance_epoch(proxy_days: dict[str, int], force: bool = False) -> bool:
    """Accept newly downloaded days into research only in large batches. Every change of
    the research dataset forces a full re-score, so trickling days in one at a time would
    keep resetting evolution. Accept when a symbol has MIN_BATCH_DAYS (or 10%) new days."""
    import json
    cur = {s: accepted(s) for s in CONTRACTS}
    new = {s: [d for d in _stored_days(s) if d not in cur[s]] for s in CONTRACTS}
    big = any(len(new[s]) >= max(MIN_BATCH_DAYS, 0.10 * proxy_days.get(s, 0)) for s in CONTRACTS)
    if not (big or (force and any(new.values()))):
        return False
    EPOCH.write_text(json.dumps({s: sorted(cur[s] | set(new[s])) for s in CONTRACTS}))
    log.info("research history advanced: %s", {s: len(v) for s, v in new.items()})
    return True


def pending_days() -> dict[str, int]:
    return {s: len([d for d in _stored_days(s) if d not in accepted(s)]) for s in CONTRACTS}


def load(symbol: str) -> pd.DataFrame:
    """Only days accepted into the current research epoch."""
    ok = accepted(symbol)
    files = sorted(f for f in (HIST / symbol).glob("*.parquet") if f.stem in ok)
    parts = [pd.read_parquet(f) for f in files]
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=["day", "minute", "open", "high", "low", "close"])
    return pd.concat(parts, ignore_index=True)


def newest_mtime(symbol: str) -> float:
    """When the accepted research history last changed."""
    return EPOCH.stat().st_mtime if EPOCH.exists() else 0.0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2016-01-01")
    ap.add_argument("--end", default="2024-01-01")
    ap.add_argument("--symbols", default="MES,MNQ")
    a = ap.parse_args()
    print(download(a.start, a.end, tuple(a.symbols.split(","))))
