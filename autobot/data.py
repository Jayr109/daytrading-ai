"""Minute-bar store for MES and MNQ, regular trading hours only (9:30-16:00 ET).

Two kinds of data, kept apart on purpose:

* proxy  - Dukascopy index CFDs (USA500 for MES, USATEC for MNQ), 1-second bars on disk,
           resampled here to 1-minute RTH bars. Used for research (train/valid/holdout).
* real   - real CME micro futures 1-minute bars: TradingView exports already on disk,
           a free daily Yahoo pull, and bars the live runner records. Every real day
           comes after the last proxy day, so agents never trained on it: it is the
           forward test.

A "day" is stored as a fixed 390-row grid (one row per RTH minute). Missing minutes are
forward-filled and flagged so features and fills stay aligned.
"""

from __future__ import annotations

import logging
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CONTRACTS, DATA, ET, RTH_OPEN_MIN, STATE

_SPAWN = multiprocessing.get_context("spawn")   # never fork: threads + fork can deadlock on Linux
log = logging.getLogger("autobot.data")

N_MIN = 390
BARS = STATE / "bars"
COLS = ["open", "high", "low", "close"]


# ----------------------------------------------------------------------------- helpers
def _to_rth_minutes(df: pd.DataFrame) -> pd.DataFrame:
    """df indexed by tz-aware timestamps (any resolution) -> 1-minute RTH bars in ET."""
    if df.empty:
        return pd.DataFrame(columns=["day", "minute", *COLS])
    idx = df.index.tz_convert(ET)
    df = df.set_axis(idx)
    m = df.resample("1min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    mins = m.index.hour * 60 + m.index.minute
    keep = (mins >= RTH_OPEN_MIN) & (mins < RTH_OPEN_MIN + N_MIN)
    m = m[keep]
    out = pd.DataFrame({
        "day": m.index.date.astype(str),
        "minute": (m.index.hour * 60 + m.index.minute - RTH_OPEN_MIN).astype(np.int16),
        **{c: m[c].to_numpy(np.float64) for c in COLS},
    })
    return out


# ----------------------------------------------------------------------------- overnight
ON_COLS = ["on_open", "on_high", "on_low", "on_close", "on_n"]
ON_MIN_BARS = 120          # an overnight session with fewer minutes is treated as missing


def _overnight_minutes(df: pd.DataFrame) -> pd.DataFrame:
    """Raw tz-aware bars -> 1-minute bars of the overnight session only (18:00-09:29 ET),
    indexed in ET, with a 'day' column naming the RTH session they lead into."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["day", *COLS])
    m = df.set_axis(df.index.tz_convert(ET)).resample("1min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    mins = m.index.hour * 60 + m.index.minute
    keep = (mins < RTH_OPEN_MIN) | (mins >= 18 * 60)
    m = m[keep].copy()
    # 18:00 ET the evening before belongs to the next day's session: shift by 6 hours
    m["day"] = (m.index + pd.Timedelta(hours=6)).date.astype(str)
    return m


def overnight_summary(minutes: pd.DataFrame) -> pd.DataFrame:
    if minutes is None or minutes.empty:
        return pd.DataFrame(columns=["day", *ON_COLS])
    g = minutes.groupby("day")
    out = pd.DataFrame({"on_open": g["open"].first(), "on_high": g["high"].max(),
                        "on_low": g["low"].min(), "on_close": g["close"].last(),
                        "on_n": g["close"].size()}).reset_index()
    return out[out["on_n"] >= ON_MIN_BARS].reset_index(drop=True)


def _on_path(symbol: str, kind: str) -> Path:
    return BARS / f"{symbol}_{kind}_on.parquet"


def load_overnight(symbol: str, kind: str) -> pd.DataFrame:
    p = _on_path(symbol, kind)
    return pd.read_parquet(p) if p.exists() else pd.DataFrame(columns=["day", *ON_COLS])


def merge_overnight(symbol: str, kind: str, raw: pd.DataFrame) -> int:
    new = overnight_summary(_overnight_minutes(raw))
    if new.empty:
        return 0
    old = load_overnight(symbol, kind)
    df = pd.concat([old, new], ignore_index=True).drop_duplicates("day", keep="first")
    df.sort_values("day").to_parquet(_on_path(symbol, kind), index=False)
    return len(set(new["day"]) - set(old["day"]))


def _proxy_on_file(path: str) -> pd.DataFrame:
    try:
        return _overnight_minutes(pd.read_parquet(path))
    except Exception as exc:
        log.warning("skip %s: %s", path, exc)
        return pd.DataFrame(columns=["day", *COLS])


def build_proxy_overnight(symbol: str, workers: int = 8, force: bool = False) -> pd.DataFrame:
    """Overnight summaries from the 1-second history (each file spans 19:00 ET the evening
    before to 18:59 ET, so a session is assembled across files)."""
    p = _on_path(symbol, "proxy")
    if p.exists() and not force:
        return pd.read_parquet(p)
    folder = DATA / "bars_1s" / CONTRACTS[symbol].proxy
    files = sorted(str(f) for f in folder.glob("*.parquet"))
    if not files:
        return pd.DataFrame(columns=["day", *ON_COLS])
    log.info("building %s overnight sessions from %d files", symbol, len(files))
    with ProcessPoolExecutor(workers, mp_context=_SPAWN) as ex:
        parts = [x for x in ex.map(_proxy_on_file, files, chunksize=8) if len(x)]
    out = overnight_summary(pd.concat(parts)) if parts else pd.DataFrame(columns=["day", *ON_COLS])
    out.to_parquet(p, index=False)
    return out


def _proxy_file(path: str) -> pd.DataFrame:
    try:
        return _to_rth_minutes(pd.read_parquet(path))
    except Exception as exc:  # corrupt file: skip, logged by caller
        log.warning("skip %s: %s", path, exc)
        return pd.DataFrame(columns=["day", "minute", *COLS])


# ----------------------------------------------------------------------------- proxy
def build_proxy(symbol: str, workers: int = 8, force: bool = False) -> pd.DataFrame:
    """1-second files on disk + any extra history the bot downloaded (autobot.history)."""
    from . import history
    out = BARS / f"{symbol}_proxy.parquet"
    base = BARS / f"{symbol}_proxy_1s.parquet"
    stale = out.exists() and history.newest_mtime(symbol) > out.stat().st_mtime
    if out.exists() and not force and not stale:
        return pd.read_parquet(out)
    if base.exists() and not force:
        df = pd.read_parquet(base)
    else:
        folder = DATA / "bars_1s" / CONTRACTS[symbol].proxy
        files = sorted(str(p) for p in folder.glob("*.parquet"))
        log.info("building %s proxy minute bars from %d files", symbol, len(files))
        with ProcessPoolExecutor(workers, mp_context=_SPAWN) as ex:
            parts = list(ex.map(_proxy_file, files, chunksize=8))
        df = pd.concat([p for p in parts if len(p)], ignore_index=True)
        df = df.drop_duplicates(["day", "minute"]).sort_values(["day", "minute"])
        df = _complete_days(df)
        df.to_parquet(base, index=False)
    extra = history.load(symbol)
    if len(extra):
        df = pd.concat([df, extra], ignore_index=True)       # 1-second-derived bars win ties
        df = df.drop_duplicates(["day", "minute"], keep="first").sort_values(["day", "minute"])
        df = _complete_days(df)
    df.to_parquet(out, index=False)
    return df


def data_version() -> str:
    """Changes whenever the research history changes; scores from different data never mix."""
    parts = []
    for s in CONTRACTS:
        d = build_proxy(s)["day"]
        parts.append(f"{s}:{d.nunique()}:{d.min()}:{d.max()}")
    return "|".join(parts)


def _complete_days(df: pd.DataFrame, min_bars: int = 370) -> pd.DataFrame:
    """Keep full sessions only (half days and gappy days would distort features)."""
    counts = df.groupby("day")["minute"].count()
    good = counts[counts >= min_bars].index
    return df[df["day"].isin(good)].reset_index(drop=True)


# ----------------------------------------------------------------------------- real
def _real_path(symbol: str) -> Path:
    return BARS / f"{symbol}_real.parquet"


def load_real(symbol: str) -> pd.DataFrame:
    p = _real_path(symbol)
    if not p.exists():
        return pd.DataFrame(columns=["day", "minute", *COLS, "source"])
    return pd.read_parquet(p)


def merge_real(symbol: str, new: pd.DataFrame, source: str) -> int:
    """Add bars to the real store. Returns how many new complete days appeared."""
    if new.empty:
        return 0
    new = new.copy()
    new["source"] = source
    old = load_real(symbol)
    before = set(old["day"]) if len(old) else set()
    df = pd.concat([old, new], ignore_index=True)
    # Prefer earlier sources for the same minute (TradingView/recorded beat Yahoo).
    df = df.drop_duplicates(["day", "minute"], keep="first").sort_values(["day", "minute"])
    df = _complete_days(df)
    df.to_parquet(_real_path(symbol), index=False)
    return len(set(df["day"]) - before)


def import_tradingview_exports() -> dict:
    """data/futures/{SYM}1_1M.parquet were pulled from TradingView Desktop earlier."""
    added = {}
    for sym in CONTRACTS:
        p = DATA / "futures" / f"{sym}1_1M.parquet"
        if p.exists():
            raw = pd.read_parquet(p)
            added[sym] = merge_real(sym, _to_rth_minutes(raw), "tradingview")
            merge_overnight(sym, "real", raw)
    return added


def pull_yahoo(days_back: int = 29) -> dict:
    """Free 1-minute CME futures bars from Yahoo (last ~30 days are available).

    Yahoo serves 1-minute history in 7-day windows only, so we walk back in chunks.
    """
    import yfinance as yf

    added = {}
    end = datetime.utcnow() + timedelta(days=1)
    for sym, c in CONTRACTS.items():
        frames = []
        stop = end
        start_limit = end - timedelta(days=days_back)
        while stop > start_limit:
            start = max(stop - timedelta(days=7), start_limit)
            try:
                h = yf.Ticker(c.yahoo).history(start=start.strftime("%Y-%m-%d"),
                                               end=stop.strftime("%Y-%m-%d"),
                                               interval="1m", auto_adjust=False,
                                               prepost=True)
                if len(h):
                    h = h.rename(columns=str.lower)[COLS]
                    frames.append(h)
            except Exception as exc:
                log.warning("yahoo %s %s..%s failed: %s", sym, start, stop, exc)
            stop = start
        if frames:
            raw = pd.concat(frames)
            raw = raw[~raw.index.duplicated()]
            added[sym] = merge_real(sym, _to_rth_minutes(raw), "yahoo")
            merge_overnight(sym, "real", raw)
        else:
            added[sym] = 0
    return added


# ----------------------------------------------------------------------------- grids
class DayGrid:
    """Bars of many days as dense [days, 390] arrays, the shape every model works on."""

    def __init__(self, df: pd.DataFrame, symbol: str):
        self.symbol = symbol
        days = sorted(df["day"].unique())
        self.days = np.array(days)
        d_idx = pd.Index(days).get_indexer(df["day"])
        shape = (len(days), N_MIN)
        self.valid = np.zeros(shape, bool)
        self.valid[d_idx, df["minute"].to_numpy()] = True
        arrs = {}
        for c in COLS:
            a = np.full(shape, np.nan)
            a[d_idx, df["minute"].to_numpy()] = df[c].to_numpy()
            # forward fill missing minutes inside a day, then backfill the very start
            a = pd.DataFrame(a.T).ffill().bfill().to_numpy().T
            arrs[c] = a
        # a forward-filled bar has no range: O=H=L=C=previous close
        for c in ("open", "high", "low"):
            arrs[c] = np.where(self.valid, arrs[c], arrs["close"])
        self.o, self.h, self.l, self.c = (arrs[c] for c in COLS)
        self.on = None        # overnight session per day: {on_open, on_high, on_low, on_close} [D]
        self.other = None     # the other index aligned minute by minute: {o, h, l, c} [D, 390]

    def __len__(self) -> int:
        return len(self.days)

    def attach_overnight(self, on: pd.DataFrame) -> "DayGrid":
        """Overnight summaries per day (NaN where a day has none)."""
        idx = pd.Index(self.days)
        self.on = {}
        for c in ("on_open", "on_high", "on_low", "on_close"):
            a = np.full(len(self.days), np.nan)
            if len(on):
                pos = idx.get_indexer(on["day"].astype(str))
                ok = pos >= 0
                a[pos[ok]] = on[c].to_numpy(np.float64)[ok]
            self.on[c] = a
        return self

    def attach_other(self, other: "DayGrid") -> "DayGrid":
        """The other index on the same days and minutes (rows of NaN where it has no data)."""
        pos = pd.Index(other.days).get_indexer(self.days)
        self.other = {}
        for k in ("o", "h", "l", "c"):
            a = np.full((len(self.days), N_MIN), np.nan)
            ok = pos >= 0
            a[ok] = getattr(other, k)[pos[ok]]
            self.other[k] = a
        return self

    def subset(self, mask: np.ndarray) -> "DayGrid":
        g = object.__new__(DayGrid)
        g.symbol = self.symbol
        g.days = self.days[mask]
        for k in ("valid", "o", "h", "l", "c"):
            setattr(g, k, getattr(self, k)[mask])
        g.on = {k: v[mask] for k, v in self.on.items()} if self.on else None
        g.other = {k: v[mask] for k, v in self.other.items()} if self.other else None
        return g


def _link(grids: dict, kind: str) -> dict:
    """Attach each grid's overnight sessions and the other index."""
    syms = list(grids)
    for s in syms:
        on = build_proxy_overnight(s) if kind == "proxy" else load_overnight(s, "real")
        grids[s].attach_overnight(on)
        other = [o for o in syms if o != s]
        if other:
            grids[s].attach_other(grids[other[0]])
    return grids


def research_grids() -> dict[str, DayGrid]:
    return _link({s: DayGrid(build_proxy(s), s) for s in CONTRACTS}, "proxy")


def real_grids() -> dict[str, DayGrid]:
    out = {}
    for s in CONTRACTS:
        df = load_real(s)
        if len(df):
            out[s] = DayGrid(df, s)
    return _link(out, "real")


def data_status() -> dict:
    """Freshness info for the dashboard."""
    st = {}
    for s in CONTRACTS:
        p = BARS / f"{s}_proxy.parquet"
        r = load_real(s)
        st[s] = {
            "proxy_days": int(pd.read_parquet(p, columns=["day"])["day"].nunique()) if p.exists() else 0,
            "real_days": int(r["day"].nunique()) if len(r) else 0,
            "real_first": str(r["day"].min()) if len(r) else None,
            "real_last": str(r["day"].max()) if len(r) else None,
            "real_sources": r.groupby("source")["day"].nunique().to_dict() if len(r) else {},
        }
    return st
