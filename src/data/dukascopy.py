"""
dukascopy.py

Free historical tick-data loader for the DayTrading AI project.

Pulls tick data (bid/ask) directly from Dukascopy's public data feed — no account,
no API key, no credit card. Used to bootstrap the tick-replay training environment
with realistic intrabar price movement.

Instruments (index proxies for our futures):
    USA500  -> USA500IDXUSD   (S&P 500  index  ~ ES / MES)
    USATEC  -> USATECHIDXUSD  (Nasdaq 100 index ~ NQ / MNQ)

Feed format (per URL, one file per hour):
    https://datafeed.dukascopy.com/datafeed/{INSTR}/{YYYY}/{MM0}/{DD}/{HH}h_ticks.bi5
    - MM0 is ZERO-INDEXED month (Jan = 00, Dec = 11).
    - Body is LZMA-compressed; each tick = 20 bytes, big-endian:
        uint32 ms_offset_from_hour, uint32 ask_pts, uint32 bid_pts,
        float32 ask_vol, float32 bid_vol
    - ask/bid are integer "points"; divide by POINT_FACTOR to get price.
    - Missing/closed hours return HTTP 404 or an empty body (handled as no ticks).

Usage:
    from data.dukascopy import download_ticks, to_seconds_bars

    df = download_ticks("USA500", "2024-06-03", "2024-06-07")   # tick DataFrame (UTC)
    bars = to_seconds_bars(df)                                   # 1s OHLCV bars
"""

from __future__ import annotations

import io
import lzma
import struct
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

import pandas as pd

# ---------------------------------------------------------------------------
# Instrument registry
# ---------------------------------------------------------------------------

# name -> (dukascopy_symbol, point_factor)
# point_factor: integer price points are divided by this to get the real price.
# For these USD indices Dukascopy uses 3 decimals -> factor 1000.
INSTRUMENTS: dict[str, tuple[str, float]] = {
    "USA500": ("USA500IDXUSD", 1000.0),   # S&P 500  -> ES / MES proxy
    "USATEC": ("USATECHIDXUSD", 1000.0),  # Nasdaq 100 -> NQ / MNQ proxy
}

_BASE = "https://datafeed.dukascopy.com/datafeed"
_RECORD = struct.Struct(">IIIff")   # 20 bytes, big-endian
_HEADERS = {"User-Agent": "Mozilla/5.0 (DayTradingAI data loader)"}


# ---------------------------------------------------------------------------
# Low-level hourly fetch
# ---------------------------------------------------------------------------

def _hour_url(symbol: str, dt: datetime) -> str:
    # Month is zero-indexed in Dukascopy's path scheme.
    return (
        f"{_BASE}/{symbol}/{dt.year:04d}/{dt.month - 1:02d}/"
        f"{dt.day:02d}/{dt.hour:02d}h_ticks.bi5"
    )


def _fetch_raw(url: str, retries: int = 3, backoff: float = 1.5) -> bytes | None:
    """Return raw .bi5 bytes, or None if the hour has no data (404/empty)."""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=_HEADERS)
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None            # market closed / no data this hour
            if attempt == retries - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries - 1:
                raise
        time.sleep(backoff ** attempt)
    return None


def fetch_hour(instrument: str, dt: datetime) -> list[tuple]:
    """
    Fetch one hour of ticks. Returns a list of
    (utc_datetime, ask, bid, ask_vol, bid_vol) tuples (possibly empty).
    """
    symbol, factor = INSTRUMENTS[instrument]
    dt = dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    hour_start = dt.replace(minute=0, second=0, microsecond=0)

    raw = _fetch_raw(_hour_url(symbol, hour_start))
    if not raw:
        return []

    try:
        body = lzma.decompress(raw)
    except lzma.LZMAError:
        return []

    out = []
    for ms, ask_pts, bid_pts, ask_vol, bid_vol in _RECORD.iter_unpack(body):
        ts = hour_start + timedelta(milliseconds=ms)
        out.append((ts, ask_pts / factor, bid_pts / factor, ask_vol, bid_vol))
    return out


# ---------------------------------------------------------------------------
# Range download
# ---------------------------------------------------------------------------

def download_ticks(
    instrument: str,
    start: str | datetime,
    end: str | datetime,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Download ticks for [start, end) and return a UTC-indexed DataFrame with
    columns: ask, bid, ask_vol, bid_vol, mid.

    start/end accept 'YYYY-MM-DD' strings or datetimes. Weekends/closed hours
    are skipped automatically (they simply return no ticks).
    """
    if instrument not in INSTRUMENTS:
        raise ValueError(f"Unknown instrument {instrument!r}. "
                         f"Valid: {list(INSTRUMENTS)}")

    start_dt = pd.Timestamp(start, tz="UTC").to_pydatetime()
    end_dt = pd.Timestamp(end, tz="UTC").to_pydatetime()

    rows: list[tuple] = []
    cur = start_dt.replace(minute=0, second=0, microsecond=0)
    n_hours = 0
    n_with_data = 0

    while cur < end_dt:
        # Skip full weekend days cheaply (Sat=5, Sun before 22:00 UTC open).
        ticks = fetch_hour(instrument, cur)
        n_hours += 1
        if ticks:
            n_with_data += 1
            rows.extend(ticks)
        if verbose and n_hours % 24 == 0:
            print(f"  [{instrument}] {cur:%Y-%m-%d %H:%M} UTC | "
                  f"{n_with_data}/{n_hours} hrs w/ data | {len(rows):,} ticks")
        cur += timedelta(hours=1)

    if not rows:
        return pd.DataFrame(columns=["ask", "bid", "ask_vol", "bid_vol", "mid"])

    df = pd.DataFrame(rows, columns=["datetime", "ask", "bid", "ask_vol", "bid_vol"])
    df = df.set_index("datetime").sort_index()
    df["mid"] = (df["ask"] + df["bid"]) / 2.0
    return df


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def to_seconds_bars(ticks: pd.DataFrame, freq: str = "1s") -> pd.DataFrame:
    """
    Aggregate a tick DataFrame (from download_ticks) into OHLCV bars on `mid`.
    Volume = tick count per bar (index CFDs have no real contract volume).
    Empty bars (no ticks) are dropped.
    """
    if ticks.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    ohlc = ticks["mid"].resample(freq).ohlc()
    vol = ticks["mid"].resample(freq).count().rename("volume")
    bars = ohlc.join(vol)
    return bars.dropna(subset=["open"])


# ---------------------------------------------------------------------------
# CLI smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Dukascopy free tick downloader")
    p.add_argument("--instrument", default="USA500", choices=list(INSTRUMENTS))
    p.add_argument("--start", default="2024-06-03")
    p.add_argument("--end", default="2024-06-04")
    args = p.parse_args()

    print(f"Downloading {args.instrument} ticks {args.start} -> {args.end} ...")
    df = download_ticks(args.instrument, args.start, args.end)
    print(f"\nTicks: {len(df):,}")
    if not df.empty:
        print(f"Range: {df.index[0]} -> {df.index[-1]}")
        print(f"Mid price: {df['mid'].min():.2f} .. {df['mid'].max():.2f}")
        bars = to_seconds_bars(df)
        print(f"1s bars: {len(bars):,}")
        print(bars.head())
