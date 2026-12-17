"""Replay a stored real futures day through the live runner, minute by minute, on paper.

    python -m autobot.dryrun --day 2026-11-25

Exercises exactly the session code path the daemon uses during market hours (feature
building, model calls, learned gates, sizing, brackets, time exits, flat-by), without
waiting for the market or touching any broker.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime

from .config import CONTRACTS, STATE, load_live_settings
from .forward import load_deployed, squad_ids
from .live import TZ, PaperBroker, ReplayFeed, Runner


def run(day: str) -> dict:
    import autobot.live as L
    L.LIVE_STATE = STATE / "dryrun_state.json"       # keep the dashboard's "Today" panel clean
    L.LIVE_LOG = STATE / "dryrun_trades.jsonl"
    agents = {}
    for aid in squad_ids():
        a = load_deployed(aid)
        if a is not None and a.g.symbol not in agents:
            agents[a.g.symbol] = a
    if not agents:
        raise SystemExit("No deployed agents yet: the forward test creates them (python -m autobot.forward).")
    feed = ReplayFeed(day)
    y, m, d = map(int, day.split("-"))
    now = {"t": datetime(y, m, d, 9, 30, tzinfo=TZ)}
    s = load_live_settings()
    r = Runner(agents, feed, PaperBroker(), s, clock=lambda: now["t"])
    # history for features must stop before the replayed day
    r.history = {sym: h[h["day"] < day] for sym, h in r.history.items()}
    for minute in range(1, 391):
        feed.minute = minute
        now["t"] = datetime(y, m, d, 9 + (30 + minute) // 60, (30 + minute) % 60, tzinfo=TZ)
        r.step()
    out = {"day": day, "agents": {s: a.id for s, a in agents.items()},
           "fills": r.broker.fills, "open_at_end": list(r.broker.open),
           "day_pnl": round(r.acct.day_pnl, 2),
           "entries": [e for e in r.events if e["kind"] == "entry"],
           "skips": [e for e in r.events if e["kind"] == "skipped"][:10]}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", required=True)
    a = ap.parse_args()
    print(json.dumps(run(a.day), indent=1, default=str))
