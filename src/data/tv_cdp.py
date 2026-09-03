"""
tv_cdp.py

Pulls real CME futures bars — WITH REAL TRADED VOLUME — out of the TradingView
Desktop app by talking to its Chrome DevTools Protocol port directly.

WHY THIS EXISTS
---------------
Every strategy measurement so far ran on Dukascopy index CFDs (USA500/USATEC).
Those track the S&P and Nasdaq closely in shape, but their "volume" is synthetic.
If a wick rejection only works when the rejection carries real participation, the
edge measurement was missing its most important input. This module closes that gap
using data Jay already pays for, at no additional cost.

HOW IT WORKS
------------
TradingView Desktop is an Electron app, so it exposes CDP. The charting library
keeps loaded bars in a PlotList on the active series, and `requestMoreData(n)`
pulls more history from TradingView's servers. We drive both over CDP from Python,
so no Claude session sits in the loop and no data passes through a chat context.

    TradingView Desktop (--remote-debugging-port=9222)
            │ CDP  (Runtime.evaluate)
            ▼
    this module  ->  requestMoreData() until satisfied  ->  read PlotList  ->  parquet

PREREQUISITE
------------
TradingView must be running WITH the debug port. A normal Start-Menu launch will
NOT work. Use launch_tradingview.ps1, or:

    & "C:\\Program Files\\WindowsApps\\TradingView.Desktop_<ver>_x64__n534cwy3pjxzj\\TradingView.exe" --remote-debugging-port=9222

Usage:
    python src/data/tv_cdp.py --symbol CME_MINI:MES1! --timeframe 60 --target-bars 20000
    python src/data/tv_cdp.py --list-targets
"""

from __future__ import annotations

import argparse
import json
import os
import time

import pandas as pd
import requests
import websocket

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(_ROOT, "data", "futures")

CDP_HOST = "127.0.0.1"
CDP_PORT = 9222

# TradingView resolution strings -> friendly filename suffix
TF_NAMES = {
    "1": "1M", "3": "3M", "5": "5M", "15": "15M", "30": "30M",
    "60": "1H", "120": "2H", "240": "4H", "1D": "1D",
}

# Expected seconds between bars, used to prove a series really is at the
# timeframe we asked for rather than a stale one the chart never switched off.
TF_SECONDS = {
    "1": 60, "3": 180, "5": 300, "15": 900, "30": 1800,
    "60": 3600, "120": 7200, "240": 14400, "1D": 86400,
}


class TVChart:
    """A CDP connection to the TradingView chart page."""

    def __init__(self, host: str = CDP_HOST, port: int = CDP_PORT, timeout: int = 30):
        self.base = f"http://{host}:{port}"
        self.timeout = timeout
        self._id = 0
        self.ws = self._connect()

    # ------------------------------------------------------------ plumbing

    def _targets(self) -> list[dict]:
        return requests.get(f"{self.base}/json/list", timeout=5).json()

    def _connect(self) -> websocket.WebSocket:
        chart = None
        for t in self._targets():
            if t.get("type") == "page" and "tradingview.com/chart" in t.get("url", ""):
                chart = t
                break
        if chart is None:
            raise RuntimeError(
                "No TradingView chart page found on the debug port.\n"
                "Is TradingView running with --remote-debugging-port=9222, "
                "and is a chart open?"
            )
        # Chrome 111+ rejects CDP WebSocket upgrades that carry a browser-style
        # Origin header, unless the app was started with --remote-allow-origins.
        # Omitting the header entirely sidesteps the check, so this works against
        # a plain --remote-debugging-port launch.
        ws = websocket.create_connection(
            chart["webSocketDebuggerUrl"], timeout=self.timeout,
            max_size=256 * 1024 * 1024, suppress_origin=True,
        )
        return ws

    def evaluate(self, expression: str, timeout: int | None = None):
        """Run JS in the page and return the parsed result."""
        self._id += 1
        msg_id = self._id
        self.ws.settimeout(timeout or self.timeout)
        self.ws.send(json.dumps({
            "id": msg_id,
            "method": "Runtime.evaluate",
            "params": {
                "expression": expression,
                "returnByValue": True,
                "awaitPromise": True,
            },
        }))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") != msg_id:
                continue                      # skip unrelated CDP events
            if "error" in msg:
                raise RuntimeError(f"CDP error: {msg['error']}")
            result = msg["result"]
            if result.get("exceptionDetails"):
                raise RuntimeError(
                    f"JS exception: {result['exceptionDetails'].get('text')}"
                )
            return result["result"].get("value")

    def close(self) -> None:
        try:
            self.ws.close()
        except Exception:
            pass

    # --------------------------------------------------------- chart control

    def state(self) -> dict:
        return json.loads(self.evaluate("""
            (() => {
              const c = window.TradingViewApi.activeChart();
              const d = c.getSeries()._series.data();
              return JSON.stringify({
                symbol: c.symbol(), resolution: c.resolution(), bars: d.size()
              });
            })()
        """))

    def set_symbol(self, symbol: str, resolution: str) -> dict:
        """
        Switch the chart to `symbol` at `resolution` and wait until BOTH have
        actually changed.

        Checking the symbol alone is not enough: when only the timeframe changes,
        the symbol already matches and the wait returns immediately against the
        previous resolution's bars. That silently produced eight identical hourly
        files. `setResolution` is also the correct call for a timeframe-only
        change — `setSymbol` does not reliably apply one.
        """
        self.evaluate(f"""
            (() => {{
              const c = window.TradingViewApi.activeChart();
              const sym = {json.dumps(symbol)};
              const res = {json.dumps(resolution)};
              if (c.symbol() === sym) c.setResolution(res);
              else c.setSymbol(sym, res);
              return 'ok';
            }})()
        """)

        want_sym = symbol.split(":")[-1]
        stable = 0
        last_bars = -1
        for _ in range(60):
            time.sleep(0.5)
            try:
                st = self.state()
            except Exception:
                continue

            if not st["symbol"].endswith(want_sym):
                continue
            if str(st["resolution"]) != str(resolution):
                continue                       # timeframe has not applied yet
            if st["bars"] <= 0:
                continue

            # Require the bar count to settle so we do not read mid-reload.
            stable = stable + 1 if st["bars"] == last_bars else 0
            last_bars = st["bars"]
            if stable >= 2:
                return st

        raise RuntimeError(
            f"Chart did not settle on {symbol} @ {resolution} "
            f"(last seen: {self.state()})"
        )

    def assert_resolution(self, df: pd.DataFrame, resolution: str) -> None:
        """
        Confirm the extracted bars really are at the requested timeframe.

        The median spacing between bars is the ground truth; the chart's reported
        resolution is not, since a stale series still reports the new value once
        the switch lands. Session gaps and holidays make the median the right
        statistic rather than the min or mean.
        """
        if len(df) < 10 or resolution not in TF_SECONDS:
            return
        expected = TF_SECONDS[resolution]
        actual = float(df.index.to_series().diff().dt.total_seconds().median())
        if abs(actual - expected) > 1.0:
            raise RuntimeError(
                f"Timeframe mismatch: asked for {resolution} "
                f"({expected:.0f}s bars) but got {actual:.0f}s bars. "
                f"The chart did not switch resolution."
            )

    def load_history(self, target_bars: int, verbose: bool = True) -> int:
        """
        Repeatedly ask TradingView for more history until we hit target_bars,
        the feed reports end-of-data, or progress stalls.
        """
        last = -1
        stalls = 0
        while True:
            info = json.loads(self.evaluate("""
                (() => {
                  const s = window.TradingViewApi.activeChart().getSeries()._series;
                  return JSON.stringify({
                    size: s.data().size(),
                    end: s.endOfData(),
                    more: s.requestMoreDataAvailable()
                  });
                })()
            """))
            size = info["size"]

            if size >= target_bars:
                if verbose:
                    print(f"    reached {size:,} bars (target {target_bars:,})")
                return size
            if info["end"] or not info["more"]:
                if verbose:
                    print(f"    end of available history at {size:,} bars")
                return size

            if size == last:
                stalls += 1
                if stalls >= 5:
                    if verbose:
                        print(f"    stalled at {size:,} bars; stopping")
                    return size
            else:
                stalls = 0
                if verbose and size % 5000 < 1000:
                    print(f"    loaded {size:,} bars ...")
            last = size

            self.evaluate("""
                (() => {
                  window.TradingViewApi.activeChart()
                    .getSeries()._series.requestMoreData(10000);
                  return 'ok';
                })()
            """)
            time.sleep(1.2)          # let the fetch land

    def read_bars(self, chunk: int = 4000) -> pd.DataFrame:
        """
        Read the loaded PlotList in chunks.

        Bar layout is [time, open, high, low, close, volume]. Chunking keeps any
        single CDP payload manageable on very long series.
        """
        size = int(self.evaluate(
            "window.TradingViewApi.activeChart().getSeries()._series.data().size()"
        ))
        rows: list[list] = []
        for start in range(0, size, chunk):
            end = min(start + chunk, size)
            part = self.evaluate(f"""
                (() => {{
                  const d = window.TradingViewApi.activeChart().getSeries()._series.data();
                  const out = [];
                  let i = 0;
                  d.each((idx, v) => {{
                    if (i >= {start} && i < {end}) out.push(v);
                    i++;
                    return false;
                  }});
                  return JSON.stringify(out);
                }})()
            """)
            rows.extend(json.loads(part))

        if not rows:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

        df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "volume"])
        df["datetime"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df = df.set_index("datetime").drop(columns=["time"])
        df = df[~df.index.duplicated(keep="last")].sort_index()
        return df


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify(df: pd.DataFrame, label: str) -> bool:
    """Sanity-check an extracted series before it is trusted or saved."""
    print(f"\n  --- verification: {label} ---")
    ok = True

    if df.empty:
        print("    FAIL: no rows")
        return False

    print(f"    rows            : {len(df):,}")
    print(f"    range           : {df.index[0]:%Y-%m-%d %H:%M} -> {df.index[-1]:%Y-%m-%d %H:%M} UTC")
    print(f"    span            : {(df.index[-1] - df.index[0]).days} days")

    # OHLC integrity
    bad = df[(df.high < df.low) | (df.high < df.open) | (df.high < df.close)
             | (df.low > df.open) | (df.low > df.close)]
    print(f"    OHLC violations : {len(bad)}")
    if len(bad):
        ok = False

    # Volume must be real, not synthetic
    zero_vol = int((df.volume <= 0).sum())
    print(f"    zero-volume bars: {zero_vol} ({100*zero_vol/len(df):.2f}%)")
    print(f"    volume median   : {df.volume.median():,.0f}   max: {df.volume.max():,.0f}")
    if df.volume.max() <= 0:
        print("    FAIL: no volume data")
        ok = False

    # Duplicates / ordering
    print(f"    duplicate stamps: {int(df.index.duplicated().sum())}")
    print(f"    monotonic       : {df.index.is_monotonic_increasing}")
    if not df.index.is_monotonic_increasing:
        ok = False

    nans = int(df.isna().sum().sum())
    print(f"    NaN cells       : {nans}")
    if nans:
        ok = False

    print(f"    price range     : {df.low.min():.2f} .. {df.high.max():.2f}")
    print(f"    VERDICT         : {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def fetch(symbol: str, resolution: str, target_bars: int,
          save: bool = True) -> pd.DataFrame:
    tv = TVChart()
    try:
        print(f"  connected. current state: {tv.state()}")
        print(f"  switching to {symbol} @ {resolution} ...")
        print(f"  {tv.set_symbol(symbol, resolution)}")
        print(f"  loading history (target {target_bars:,} bars) ...")
        tv.load_history(target_bars)
        print("  reading bars ...")
        df = tv.read_bars()
    finally:
        tv.close()

    label = f"{symbol} @ {TF_NAMES.get(resolution, resolution)}"
    TVChart.assert_resolution(None, df, resolution)
    if not verify(df, label):
        print("\n  WARNING: verification failed — not saving.")
        return df

    if save:
        os.makedirs(OUT_DIR, exist_ok=True)
        short = symbol.split(":")[-1].replace("!", "")
        path = os.path.join(OUT_DIR, f"{short}_{TF_NAMES.get(resolution, resolution)}.parquet")
        df.to_parquet(path)
        print(f"\n  saved -> {os.path.relpath(path, _ROOT)}  ({len(df):,} bars)")
    return df


def main() -> None:
    p = argparse.ArgumentParser(description="Extract real futures bars from TradingView")
    p.add_argument("--symbol", default="CME_MINI:MES1!")
    p.add_argument("--timeframe", default="60", help="1, 5, 15, 60, 1D ...")
    p.add_argument("--target-bars", type=int, default=20000)
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--list-targets", action="store_true")
    args = p.parse_args()

    if args.list_targets:
        for t in requests.get(f"http://{CDP_HOST}:{CDP_PORT}/json/list", timeout=5).json():
            print(f"  [{t.get('type')}] {t.get('url', '')[:90]}")
        return

    fetch(args.symbol, args.timeframe, args.target_bars, save=not args.no_save)


if __name__ == "__main__":
    main()
