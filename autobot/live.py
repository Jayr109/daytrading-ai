"""Real-time runner: minute-by-minute decisions, bracket orders, hard risk guards.

The runner trades exactly the way agents were trained: at the close of each minute it
computes the same features, asks the same model, and sends a bracket (stop + target)
sized by the same account rules. Exits on time or at 15:55 ET are market orders.

Brokers
  paper     simulated fills on the live bars (default, nothing leaves this computer)
  tradovate direct Tradovate REST API; needs API access on the account and keys in .env
  webhook   JSON to a bridge such as TradersPost or PickMyTrade, which routes to Tradovate.
            This is the usual way to automate a prop account that has no API add-on.

Real orders need ALL of: a champion that cleared the live gate, AUTOBOT_LIVE=true in .env,
credentials in .env, and no STOP_TRADING file in the project folder. Any one missing
means paper only.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from . import features as F
from .agent import Agent
from .config import (CONTRACTS, ET, RESEARCH, FLAT_BY_MIN, KILL_SWITCH, RTH_OPEN_MIN, SLIPPAGE_TICKS, STATE,
                     kill_switch_on,
                     LiveSettings, load_live_settings)
from .data import (COLS, N_MIN, DayGrid, _overnight_minutes, load_overnight, load_real, merge_real,
                   overnight_summary)
from .prop import Account
from .sim import FLAT_BAR, LAST_T, MIN_STOP_PTS

log = logging.getLogger("autobot.live")
TZ = ZoneInfo(ET)
LIVE_STATE = STATE / "live_state.json"
LIVE_LOG = STATE / "live_trades.jsonl"


# ============================================================================ feeds
class Feed:
    name = "feed"
    realtime = True

    def today_bars(self, symbol: str) -> pd.DataFrame:
        """Completed 1-minute RTH bars of today: columns minute, open, high, low, close."""
        raise NotImplementedError

    def today_overnight(self, symbol: str) -> dict | None:
        """Tonight's overnight session leading into today (18:00 ET yesterday to 09:29 ET),
        from the raw bars the last today_bars() call fetched. None if unavailable."""
        raw = getattr(self, "_raw", {}).get(symbol)
        if raw is None or len(raw) == 0:
            return None
        on = overnight_summary(_overnight_minutes(raw))
        today = datetime.now(TZ).date().isoformat()
        row = on[on["day"] == today]
        return row.iloc[0].to_dict() if len(row) else None


class TradingViewFeed(Feed):
    """Reads bars from TradingView Desktop over its debug port (launch it with
    --remote-debugging-port=9222). Real time if your TradingView has CME real-time data."""
    name = "tradingview"

    def __init__(self):
        import sys
        sys.path.insert(0, str(STATE.parent / "src" / "data"))
        from tv_cdp import TVChart  # type: ignore
        self.chart = TVChart()

    def today_bars(self, symbol: str) -> pd.DataFrame:
        self.chart.set_symbol(CONTRACTS[symbol].tradingview, "1")
        df = self.chart.read_bars()
        self._raw = {**getattr(self, "_raw", {}), symbol: df}
        return _today_rth(df)


class YahooFeed(Feed):
    """Free but ~10 minutes delayed for CME. Paper trading only, never live."""
    name = "yahoo"
    realtime = False

    def today_bars(self, symbol: str) -> pd.DataFrame:
        import yfinance as yf
        # period="1d" is intermittently rejected for futures ("possibly delisted"); 5 days
        # always works and _today_rth keeps only today's completed session bars
        h = yf.Ticker(CONTRACTS[symbol].yahoo).history(period="5d", interval="1m", prepost=True)
        h = h.rename(columns=str.lower)[COLS]
        self._raw = {**getattr(self, "_raw", {}), symbol: h}
        return _today_rth(h)


class TradovateFeed(Feed):
    """Tradovate market-data websocket, 1-minute chart bars."""
    name = "tradovate"

    def __init__(self, api: "TradovateAPI"):
        import websocket
        self.api = api
        url = ("wss://md.tradovateapi.com/v1/websocket" if api.s.environment == "live"
               else "wss://md-demo.tradovateapi.com/v1/websocket")
        self.ws = websocket.create_connection(url, timeout=15)
        self.ws.recv()  # 'o'
        self._id = 0
        self._send("authorize", api.md_token)
        self.bars: dict[str, dict] = {}
        self.lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()
        for sym in CONTRACTS:
            self._send("md/getChart", json.dumps({
                "symbol": api.front_month(sym),
                "chartDescription": {"underlyingType": "MinuteBar", "elementSize": 1,
                                     "elementSizeUnit": "UnderlyingUnits", "withHistogram": False},
                "timeRange": {"asMuchAsElements": 500}}), tag=sym)

    def _send(self, url, body="", tag=None):
        self._id += 1
        if tag:
            self.bars.setdefault(f"req{self._id}", {"sym": tag})
        self.ws.send(f"{url}\n{self._id}\n\n{body}")

    def _loop(self):
        last_hb = time.time()
        while True:
            try:
                msg = self.ws.recv()
            except Exception as exc:
                log.error("tradovate md socket closed: %s", exc)
                return
            if time.time() - last_hb > 2.5:
                self.ws.send("[]")
                last_hb = time.time()
            if not msg.startswith("a"):
                continue
            for item in json.loads(msg[1:]):
                for ch in (item.get("d") or {}).get("charts", []) if isinstance(item, dict) else []:
                    with self.lock:
                        store = self.bars.setdefault(f"chart{ch.get('id')}", {})
                        for b in ch.get("bars", []):
                            store[b["timestamp"]] = b
                # map chart ids to symbols from the subscription responses
                if isinstance(item, dict) and item.get("i") and "d" in item:
                    req = self.bars.get(f"req{item['i']}")
                    rid = (item["d"] or {}).get("realtimeId") if isinstance(item["d"], dict) else None
                    if req and rid:
                        self.bars[f"sym{req['sym']}"] = f"chart{rid}"

    def today_bars(self, symbol: str) -> pd.DataFrame:
        with self.lock:
            key = self.bars.get(f"sym{symbol}")
            raw = list(self.bars.get(key, {}).values()) if key else []
        if not raw:
            return pd.DataFrame(columns=["minute", *COLS])
        df = pd.DataFrame(raw)
        df.index = pd.to_datetime(df["timestamp"], utc=True)
        self._raw = {**getattr(self, "_raw", {}), symbol: df[COLS]}
        return _today_rth(df[COLS])


class ReplayFeed(Feed):
    """Replays a stored real day minute by minute. Used by tests and the dry run."""
    name = "replay"

    def __init__(self, day: str):
        self.day = day
        self.minute = 0
        self.frames = {s: (lambda d: d[d["day"] == day])(load_real(s)) for s in CONTRACTS}

    def today_bars(self, symbol: str) -> pd.DataFrame:
        df = self.frames[symbol]
        return df[df["minute"] < self.minute][["minute", *COLS]].reset_index(drop=True)

    def today_overnight(self, symbol: str) -> dict | None:
        on = load_overnight(symbol, "real")
        row = on[on["day"] == self.day]
        return row.iloc[0].to_dict() if len(row) else None


def _today_rth(df: pd.DataFrame) -> pd.DataFrame:
    """Completed bars of today's session only (the forming bar is dropped)."""
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=["minute", *COLS])
    idx = df.index.tz_convert(ET)
    now = datetime.now(TZ)
    today = now.date()
    m = idx.hour * 60 + idx.minute - RTH_OPEN_MIN
    keep = (idx.date == today) & (m >= 0) & (m < N_MIN) & (idx + pd.Timedelta(minutes=1) <= now)
    out = df[keep].copy()
    out.insert(0, "minute", m[keep])
    return out.reset_index(drop=True)


# ============================================================================ brokers
@dataclass
class Order:
    symbol: str
    side: int               # +1 long, -1 short
    qty: int
    stop: float
    target: float
    entry_ref: float
    opened_min: int
    exit_by_min: int
    agent_id: str
    oid: str = ""


class PaperBroker:
    name = "paper"
    real = False

    def __init__(self):
        self.open: dict[str, Order] = {}
        self.fills: list[dict] = []

    def enter(self, o: Order) -> bool:
        o.oid = uuid.uuid4().hex[:8]
        self.open[o.symbol] = o
        return True

    def on_bar(self, symbol: str, minute: int, bar: dict) -> dict | None:
        """Pessimistic bracket handling identical to research fills."""
        o = self.open.get(symbol)
        if o is None or minute < o.opened_min:
            return None
        spec = CONTRACTS[symbol]
        slip = SLIPPAGE_TICKS * spec.tick
        if minute == o.opened_min:
            o.entry_ref = bar["open"] + o.side * slip
            o.stop = o.entry_ref - o.side * abs(o.stop)
            o.target = o.entry_ref + o.side * abs(o.target)
        hit_stop = bar["low"] <= o.stop if o.side == 1 else bar["high"] >= o.stop
        hit_tgt = (bar["high"] >= o.target + spec.tick) if o.side == 1 else (bar["low"] <= o.target - spec.tick)
        px = None
        why = None
        if hit_stop:
            lvl = o.stop
            if minute > o.opened_min:          # a bar that opens through the stop fills at that open
                lvl = min(lvl, bar["open"]) if o.side == 1 else max(lvl, bar["open"])
            px, why = lvl - o.side * slip, "stop"
        elif hit_tgt:
            px, why = o.target, "target"
        elif minute >= o.exit_by_min:
            px, why = bar["close"] - o.side * slip, "time"
        if px is None:
            return None
        return self._close(o, px, why, minute)

    def flatten(self, symbol: str, price: float, minute: int, why: str) -> dict | None:
        o = self.open.get(symbol)
        if o is None:
            return None
        slip = SLIPPAGE_TICKS * CONTRACTS[symbol].tick
        return self._close(o, price - o.side * slip, why, minute)

    def _close(self, o: Order, px: float, why: str, minute: int) -> dict:
        spec = CONTRACTS[o.symbol]
        pnl = (o.side * (px - o.entry_ref) * spec.dollars_per_point - spec.commission_rt) * o.qty
        del self.open[o.symbol]
        fill = {"symbol": o.symbol, "side": o.side, "qty": o.qty, "entry": o.entry_ref, "exit": px,
                "why": why, "pnl": round(pnl, 2), "minute": minute, "agent": o.agent_id}
        self.fills.append(fill)
        return fill


def _estimate_exit(o: Order, bar: dict, why: str, price: float | None = None) -> dict:
    """Best estimate of a real-broker exit (the exchange fill is not read back), using the
    same pessimistic rules as research: stop before target, one tick of slippage."""
    spec = CONTRACTS[o.symbol]
    slip = SLIPPAGE_TICKS * spec.tick
    if price is not None:
        px = price - o.side * slip
    elif (bar["low"] <= o.stop) if o.side == 1 else (bar["high"] >= o.stop):
        px = o.stop - o.side * slip
    elif (bar["high"] >= o.target) if o.side == 1 else (bar["low"] <= o.target):
        px = o.target
    else:
        px = bar["close"] - o.side * slip
    entry = o.entry_ref + o.side * slip
    pnl = (o.side * (px - entry) * spec.dollars_per_point - spec.commission_rt) * o.qty
    return {"symbol": o.symbol, "side": o.side, "qty": o.qty, "entry": entry, "exit": px, "why": why,
            "pnl": round(pnl, 2), "estimated": True, "agent": o.agent_id}


class TradovateAPI:
    """Minimal Tradovate REST client (auth, contracts, OSO brackets, liquidation)."""

    def __init__(self, s: LiveSettings):
        self.s = s
        self.base = ("https://live.tradovateapi.com/v1" if s.environment == "live"
                     else "https://demo.tradovateapi.com/v1")
        r = requests.post(f"{self.base}/auth/accesstokenrequest", json={
            "name": s.username, "password": s.password, "appId": s.app_id,
            "appVersion": s.app_version, "cid": s.cid, "sec": s.sec,
            "deviceId": f"autobot-{uuid.getnode():x}"}, timeout=15)
        r.raise_for_status()
        j = r.json()
        if "accessToken" not in j:
            raise RuntimeError(f"Tradovate auth refused: {j.get('errorText') or j}")
        self.token, self.md_token = j["accessToken"], j.get("mdAccessToken", j["accessToken"])
        self.expires = time.time() + 75 * 60
        accts = self._get("/account/list")
        match = [a for a in accts if a["name"] == s.account_spec] or accts[:1]
        if not match:
            raise RuntimeError("No Tradovate account visible to these credentials")
        self.account = match[0]
        self._contracts: dict[str, dict] = {}

    def _h(self):
        if time.time() > self.expires:
            j = requests.get(f"{self.base}/auth/renewaccesstoken",
                             headers={"Authorization": f"Bearer {self.token}"}, timeout=15).json()
            self.token = j.get("accessToken", self.token)
            self.expires = time.time() + 75 * 60
        return {"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"}

    def _get(self, path, **params):
        r = requests.get(self.base + path, headers=self._h(), params=params, timeout=15)
        r.raise_for_status()
        return r.json()

    def _post(self, path, body):
        r = requests.post(self.base + path, headers=self._h(), json=body, timeout=15)
        r.raise_for_status()
        return r.json()

    def front_month(self, symbol: str) -> str:
        if symbol not in self._contracts:
            sug = self._get("/contract/suggest", t=symbol, l=1)
            self._contracts[symbol] = sug[0]
        return self._contracts[symbol]["name"]

    def contract_id(self, symbol: str) -> int:
        self.front_month(symbol)
        return self._contracts[symbol]["id"]


class TradovateBroker:
    name = "tradovate"
    real = True

    def __init__(self, api: TradovateAPI):
        self.api = api
        self.open: dict[str, Order] = {}

    def enter(self, o: Order) -> bool:
        a = self.api
        buy, sell = ("Buy", "Sell") if o.side == 1 else ("Sell", "Buy")
        body = {"accountSpec": a.account["name"], "accountId": a.account["id"],
                "action": buy, "symbol": a.front_month(o.symbol), "orderQty": o.qty,
                "orderType": "Market", "isAutomated": True,
                "bracket1": {"action": sell, "orderType": "Stop", "stopPrice": o.stop},
                "bracket2": {"action": sell, "orderType": "Limit", "price": o.target}}
        j = a._post("/order/placeoso", body)
        if j.get("failureReason") or j.get("errorText"):
            log.error("order rejected: %s", j)
            return False
        o.oid = str(j.get("orderId"))
        self.open[o.symbol] = o
        return True

    def on_bar(self, symbol, minute, bar):
        o = self.open.get(symbol)
        if o is None:
            return None
        pos = [p for p in self.api._get("/position/list")
               if p["contractId"] == self.api.contract_id(symbol) and p["netPos"] != 0]
        if not pos:              # bracket filled at the exchange
            del self.open[symbol]
            return {**_estimate_exit(o, bar, "bracket"), "minute": minute}
        if minute >= o.exit_by_min:
            return self.flatten(symbol, bar["close"], minute, "time")
        return None

    def flatten(self, symbol, price, minute, why):
        self.api._post("/order/liquidateposition", {"accountId": self.api.account["id"],
                                                    "contractId": self.api.contract_id(symbol),
                                                    "admin": False})
        o = self.open.pop(symbol, None)
        if o is None:
            return None
        return {**_estimate_exit(o, {}, why, price=price), "minute": minute}


class WebhookBroker(TradovateBroker):
    """Sends TradersPost-style JSON. Confirm the payload in your bridge's docs once."""
    name = "webhook"
    real = True

    def __init__(self, url: str):
        self.url = url
        self.open = {}

    def _send(self, payload: dict) -> bool:
        r = requests.post(self.url, json=payload, timeout=10)
        ok = r.status_code < 300
        if not ok:
            log.error("webhook refused %s: %s", r.status_code, r.text[:200])
        return ok

    def enter(self, o: Order) -> bool:
        ok = self._send({"ticker": o.symbol, "action": "buy" if o.side == 1 else "sell",
                         "quantity": o.qty, "orderType": "market",
                         "stopLoss": {"type": "stop", "stopPrice": round(o.stop, 2)},
                         "takeProfit": {"limitPrice": round(o.target, 2)}})
        if ok:
            self.open[o.symbol] = o
        return ok

    def on_bar(self, symbol, minute, bar):
        o = self.open.get(symbol)
        if o is None:
            return None
        hit = ((bar["low"] <= o.stop or bar["high"] >= o.target) if o.side == 1
               else (bar["high"] >= o.stop or bar["low"] <= o.target))
        if hit:
            del self.open[symbol]
            return {**_estimate_exit(o, bar, "bracket"), "minute": minute}
        if minute >= o.exit_by_min:
            return self.flatten(symbol, bar["close"], minute, "time")
        return None

    def flatten(self, symbol, price, minute, why):
        self._send({"ticker": symbol, "action": "exit"})
        o = self.open.pop(symbol, None)
        if o is None:
            return None
        return {**_estimate_exit(o, {}, why, price=price), "minute": minute}


# ============================================================================ runner
def _clock_str(minute: int) -> str:
    t = 9 * 60 + 30 + int(minute)
    return f"{t // 60}:{t % 60:02d}"


class Runner:
    """Drives one agent per symbol through a session."""

    def __init__(self, agents: dict[str, Agent], feed: Feed, broker, settings: LiveSettings,
                 account: Account | None = None, clock=None, flat_bar: int = FLAT_BAR):
        self.agents = agents
        self.feed = feed
        self.broker = broker
        self.s = settings
        self.acct = account or Account(risk=next(iter(agents.values())).g.risk())
        self.clock = clock or (lambda: datetime.now(TZ))
        self.history = {s: load_real(s) for s in CONTRACTS}         # both: cross-market features
        self.on_history = {s: load_overnight(s, "real") for s in CONTRACTS}
        self.today = {s: pd.DataFrame(columns=["minute", *COLS]) for s in CONTRACTS}
        self.trades_today = {s: 0 for s in agents}
        self.free_at = {s: -1 for s in agents}
        self.last_min = {s: -1 for s in agents}
        self.halted = False
        self.events: list[dict] = []
        self.flat_bar = flat_bar            # earlier on half days (12:55 ET)
        self.last_close: dict[str, float] = {}
        self.watch = {s: {"agent": a.id, "status": "waiting for the first bar"} for s, a in agents.items()}
        self._write_state()                       # a fresh session clears yesterday's panel
        self.last_entry = min(LAST_T, flat_bar - 25)

    def _day_grid(self, symbol: str, today: pd.DataFrame, day: str) -> DayGrid | None:
        hist = self.history[symbol]
        hist = hist[hist["day"] < day].tail(N_MIN * 15)
        t = today.copy()
        t["day"] = day
        parts = [x[["day", "minute", *COLS]] for x in (hist, t) if len(x)]
        if not parts:
            return None
        return DayGrid(pd.concat(parts, ignore_index=True), symbol)

    def _grid(self, symbol: str, today: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Features for today exactly as research computes them: own bars, the overnight
        session, and the other index's bars, all up to the current minute only."""
        day = self.clock().date().isoformat()
        g = self._day_grid(symbol, today, day)
        on = self.on_history[symbol]
        on = on[on["day"] < day]
        tonight = self.feed.today_overnight(symbol)
        if tonight:
            on = pd.concat([on, pd.DataFrame([{**tonight, "day": day}])], ignore_index=True)
        g.attach_overnight(on)
        m = int(today["minute"].max()) if len(today) else -1
        for o in CONTRACTS:
            if o == symbol:
                continue
            ot = self.today.get(o, pd.DataFrame(columns=["minute", *COLS]))
            og = self._day_grid(o, ot[ot["minute"] <= m], day)      # never past this minute
            if og is not None:
                g.attach_other(og)
        X, atr = F.compute(g)
        return X[-1], atr[-1]

    def _event(self, kind: str, **kw):
        e = {"time": self.clock().strftime("%H:%M:%S"), "kind": kind, **kw}
        self.events.append(e)
        with open(LIVE_LOG, "a") as fh:
            fh.write(json.dumps(e, default=str) + "\n")
        log.info("%s %s", kind, kw)

    def step(self) -> None:
        """Process every newly completed minute for every symbol."""
        if kill_switch_on(KILL_SWITCH) and not self.halted:
            self.halted = True
            self._event("kill_switch", detail="STOP_TRADING file found; flattening and halting")
        # fetch BOTH indices first, so every decision sees the other one at the same minute
        for sym in CONTRACTS:
            try:
                self.today[sym] = self.feed.today_bars(sym)
            except Exception as exc:
                if sym in self.agents:
                    raise
                log.warning("no %s bars for cross-market features: %s", sym, exc)
        for sym, agent in self.agents.items():
            bars = self.today[sym]
            if bars.empty:
                self.watch[sym]["status"] = "no bars yet from the feed"
                continue
            for _, b in bars[bars["minute"] > self.last_min[sym]].iterrows():
                self._on_minute(sym, agent, int(b["minute"]), b, bars)
                self.last_min[sym] = int(b["minute"])
            if len(bars):
                self.watch[sym]["last_bar"] = _clock_str(int(bars["minute"].max()))
                self.watch[sym]["price"] = round(float(bars["close"].iloc[-1]), 2)
        self._write_state()

    def _on_minute(self, sym, agent: Agent, m: int, bar, bars: pd.DataFrame):
        self.last_close[sym] = float(bar["close"])
        fill = self.broker.on_bar(sym, m, bar.to_dict())
        if fill:
            # research lets the next decision happen at exit + 1 + cooldown; so must we
            self.free_at[sym] = m + 1 + agent.g.cooldown
            if fill.get("pnl") is not None:
                self.acct.balance += fill["pnl"]
                self.acct.day_pnl += fill["pnl"]
                self.acct.day_trades += 1
            self._event("exit", **fill)
        if sym in self.broker.open and (m >= self.flat_bar or self.halted):
            f = self.broker.flatten(sym, float(bar["close"]), m, "flat_by" if not self.halted else "kill")
            self.free_at[sym] = m + 1 + agent.g.cooldown
            self._event("exit", **(f or {}))
        if self.halted or sym in self.broker.open:
            return
        g = agent.g
        w = self.watch[sym]
        if sym in self.broker.open:
            w["status"] = "in a trade"
        if not (g.start_min <= m <= min(g.end_min, self.last_entry)):
            w["status"] = (f"outside its trading window ({_clock_str(g.start_min)}-"
                           f"{_clock_str(min(g.end_min, self.last_entry))} ET)")
            return
        if m < self.free_at[sym]:
            w["status"] = f"cooling down until {_clock_str(self.free_at[sym])} ET"
            return
        if self.trades_today[sym] >= g.max_trades or not self.acct.can_trade():
            w["status"] = "done for the day (trade limit, daily stop or profit cap)"
            return
        if self.acct.day_pnl <= -self.s.hard_daily_stop:
            return
        if (m - g.start_min) % RESEARCH.candidate_every:
            return
        x_day, atr_day = self._grid(sym, bars[bars["minute"] <= m])
        x = x_day[m]
        xs = x[agent.cols][None, :]
        preds = {d: (agent.models[d].predict(xs)[0] if d in agent.models else -9.0) for d in (1, -1)}
        d = 1 if preds[1] >= preds[-1] else -1
        p = preds[d]
        w.update(last_check=_clock_str(m), best_side="long" if d == 1 else "short",
                 predicted_r=round(float(p), 3), needs_r=round(float(agent.thr), 3))
        if p <= agent.thr:
            w["status"] = "watching: no setup strong enough yet"
            return
        from .agent import context_keys
        ctx = context_keys(x, m, d)
        if any(c in agent.gates for c in ctx):
            w["status"] = "skipped a setup because of a learned lesson"
            self._event("skipped", symbol=sym, reason=f"learned gate: {[c for c in ctx if c in agent.gates]}")
            return
        spec = CONTRACTS[sym]
        stop_pts = max(g.stop_atr * float(atr_day[m]), MIN_STOP_PTS[sym])
        stop_pts = np.ceil(stop_pts / spec.tick) * spec.tick
        tgt_pts = np.ceil(g.rr * stop_pts / spec.tick) * spec.tick
        risk_pc = (stop_pts + 2 * SLIPPAGE_TICKS * spec.tick) * spec.dollars_per_point + spec.commission_rt
        qty = min(self.acct.size(risk_pc), self.s.max_micros)
        if qty <= 0:
            return
        ref = float(bar["close"])
        o = Order(sym, d, int(qty), stop=ref - d * stop_pts if self.broker.real else stop_pts,
                  target=ref + d * tgt_pts if self.broker.real else tgt_pts, entry_ref=ref,
                  opened_min=m + 1, exit_by_min=min(m + g.hold, self.flat_bar), agent_id=agent.id)
        if self.broker.enter(o):
            w["status"] = f"entered {'long' if d == 1 else 'short'} at {_clock_str(m + 1)} ET"
            self.trades_today[sym] += 1
            self.free_at[sym] = m + 1
            self._event("entry", symbol=sym, side="long" if d == 1 else "short", qty=int(qty),
                        pred_r=round(float(p), 3), stop_pts=float(stop_pts), target_pts=float(tgt_pts),
                        reason=f"model expects {p:+.2f}R; context {ctx}", broker=self.broker.name)
        self._write_state()

    def _write_state(self):
        LIVE_STATE.write_text(json.dumps({
            "updated": self.clock().isoformat(), "broker": self.broker.name, "feed": self.feed.name,
            "agents": {s: a.id for s, a in self.agents.items()}, "day_pnl": round(self.acct.day_pnl, 2),
            "watch": self.watch, "trades_today": self.trades_today,
            "balance": round(self.acct.balance, 2), "floor": round(self.acct.floor, 2),
            "open": {s: o.__dict__ for s, o in self.broker.open.items()}, "halted": self.halted,
            "events": self.events[-40:]}, default=str, indent=1))


def choose_broker_and_feed(champion_ok: bool):
    """Paper unless every live condition holds. Returns (broker, feed, reason)."""
    s = load_live_settings()
    import os
    broker_kind = os.environ.get("AUTOBOT_BROKER", "tradovate")
    want_live = s.enabled and champion_ok and not kill_switch_on(KILL_SWITCH)
    reasons = []
    if not s.enabled:
        reasons.append("AUTOBOT_LIVE is not true in .env")
    if not champion_ok:
        reasons.append("no agent has cleared the live gate")
    if kill_switch_on(KILL_SWITCH):
        reasons.append("STOP_TRADING file present")
    feed = None
    api = None
    if want_live and broker_kind == "tradovate" and s.username:
        try:
            api = TradovateAPI(s)
            feed = TradovateFeed(api)
            return TradovateBroker(api), feed, "LIVE via Tradovate API"
        except Exception as exc:
            reasons.append(f"Tradovate login failed: {exc}")
    if want_live and broker_kind == "webhook" and os.environ.get("AUTOBOT_WEBHOOK_URL"):
        try:
            feed = TradingViewFeed()
            return WebhookBroker(os.environ["AUTOBOT_WEBHOOK_URL"]), feed, "LIVE via webhook bridge"
        except Exception as exc:
            reasons.append(f"webhook mode needs a real-time feed: {exc}")
    # Paper mode reads Yahoo (delayed, but paper fills come from the bars themselves, so the
    # result is the same). TradingView is left alone so the bot never switches your charts.
    for make in (YahooFeed,):
        try:
            feed = make()
            break
        except Exception as exc:
            reasons.append(f"{make.__name__} unavailable: {exc}")
    return PaperBroker(), feed, "PAPER: " + "; ".join(reasons)
