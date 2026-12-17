"""Forward test on real MES/MNQ futures days, the only evidence that counts.

The squad is the top agents from the hall of fame. Each one:
  * is refit on all proxy history plus every real day *before* the day it trades
    (walk-forward, refit every REFIT_EVERY days), learning from its forward mistakes
  * trades each new real day on paper with the same fill model as research
  * runs a chronological Tradeify Select 50K attempt; when it passes it moves to a funded
    Flex account and collects payouts; when an account dies a new attempt starts next day

Results are stored per agent in forward/<id>.pkl under the state folder
(LOCALAPPDATA/autobot/state) and summarised for the
dashboard and the live gate.
"""

from __future__ import annotations

import logging
import multiprocessing
import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from . import features as F
from .agent import Agent, Genome, build_segment, concat_segments, day_arrays, trade_stats
from .config import GATE, RESEARCH, RULES, STATE
from .data import real_grids, research_grids
from .prop import Account
from .sim import bracket_outcomes

_SPAWN = multiprocessing.get_context("spawn")   # never fork: threads + fork can deadlock on Linux
log = logging.getLogger("autobot.forward")
FWD = STATE / "forward"
REFIT_EVERY = 5
SQUAD_SIZE = 6


@dataclass
class Ledger:
    agent_id: str
    joined: str                                   # first real day it was eligible to trade
    days: list = field(default_factory=list)      # [{day, trades:[...], pnl_1lot, random_pnl_1lot}]
    attempts: list = field(default_factory=list)  # finished attempts (summaries)
    account: Account | None = None                # attempt in progress
    account_start: str | None = None
    equity: list = field(default_factory=list)    # [(day, phase, balance, floor)]
    last_refit_day: str | None = None
    refits: int = 0
    lessons: list = field(default_factory=list)


def _ledger_path(agent_id: str):
    return FWD / f"{agent_id}.pkl"


def load_ledger(agent_id: str) -> Ledger | None:
    p = _ledger_path(agent_id)
    if p.exists():
        with open(p, "rb") as fh:
            return pickle.load(fh)
    return None


def _save_ledger(lg: Ledger) -> None:
    with open(_ledger_path(lg.agent_id), "wb") as fh:
        pickle.dump(lg, fh)


# ---------------------------------------------------------------------------- one agent
def _proxy_segment(g: Genome, proxy, Xp, atrp):
    out = bracket_outcomes(proxy[g.symbol], atrp[g.symbol], g.stop_atr, g.rr, g.hold)
    idx = np.arange(1, len(proxy[g.symbol]))
    return build_segment(Xp[g.symbol], out, idx, proxy[g.symbol].days)


def advance_agent(agent_id: str) -> dict:
    """Trade every real day this agent has not seen yet. Safe to call repeatedly."""
    import warnings
    warnings.filterwarnings("ignore")
    from .evolve import load_agent
    base = load_agent(agent_id)
    g = base.g
    real = real_grids().get(g.symbol)
    if real is None or len(real) < 2:
        return {"id": agent_id, "new_days": 0}
    Xr, atrr = F.compute(real)
    out_r = bracket_outcomes(real, atrr, g.stop_atr, g.rr, g.hold)
    lg = load_ledger(agent_id) or Ledger(agent_id, joined=str(real.days[1]))
    done = {d["day"] for d in lg.days}
    todo = [i for i in range(1, len(real)) if str(real.days[i]) not in done
            and str(real.days[i]) >= lg.joined]
    if not todo:
        return {"id": agent_id, "new_days": 0}

    proxy = research_grids()
    Xp, atrp = {}, {}
    pg = proxy[g.symbol]
    Xp[g.symbol], atrp[g.symbol] = F.compute(pg)
    proxy_seg = _proxy_segment(g, proxy, Xp, atrp)

    agent: Agent = base
    fwd_trades = [t for d in lg.days for t in d["trade_objs"]]
    since_refit = REFIT_EVERY  # force a refit before the first forward day
    if lg.last_refit_day is not None:
        since_refit = sum(1 for d in lg.days if d["day"] > lg.last_refit_day)
    deployed = _load_deployed(agent_id)
    for i in todo:
        if deployed is None or since_refit >= REFIT_EVERY:
            past = np.arange(1, i)
            train = proxy_seg if len(past) == 0 else concat_segments(
                proxy_seg, build_segment(Xr, out_r, past, real.days))
            deployed = Agent(g, agent_id)
            deployed.learn(train, extra_forward=fwd_trades)
            deployed.oof_trades = []
            _save_deployed(deployed)
            lg.last_refit_day = str(real.days[i - 1])
            lg.refits += 1
            lg.lessons = deployed.lessons
            since_refit = 0
        seg = build_segment(Xr, out_r, np.array([i]), real.days)
        trades = deployed.trade(seg, deployed.predict(seg))[0]
        twin = deployed.random_twin(seg, [trades], seed=i)[0]
        fwd_trades.extend(trades)
        # chronological Tradeify attempt
        if lg.account is None or not lg.account.active:
            if lg.account is not None:
                lg.attempts.append(_summarise(lg.account, lg.account_start, str(real.days[i - 1])))
            lg.account = Account(risk=g.risk())
            lg.account_start = str(real.days[i])
        taken = []
        for t in trades:
            if not lg.account.can_trade():
                break
            usd = lg.account.trade(t.pnl, t.risk)
            taken.append({"t": t.t, "side": "long" if t.d == 1 else "short", "pnl_1lot": round(t.pnl, 2),
                          "usd": round(usd, 2), "pred_r": round(t.pred, 3), "ctx": t.ctx})
        lg.account.end_day()
        lg.days.append({"day": str(real.days[i]), "trade_objs": trades, "trades": taken,
                        "pnl_1lot": round(sum(t.pnl for t in trades), 2),
                        "random_pnl_1lot": round(sum(t.pnl for t in twin), 2),
                        "random_trades": twin})
        lg.equity.append((str(real.days[i]), lg.account.phase, round(lg.account.balance, 2),
                          round(lg.account.floor, 2)))
        since_refit += 1
    _save_ledger(lg)
    return {"id": agent_id, "new_days": len(todo)}


def _summarise(a: Account, start: str, end: str) -> dict:
    return {"start": start, "end": end, "result": a.phase, "eval_days": a.eval_days,
            "funded_days": a.funded_days, "payouts": [round(p, 2) for p in a.payouts],
            "net_to_trader": round(a.net_to_trader(), 2)}


def _deployed_path(agent_id: str):
    return FWD / f"{agent_id}.deployed.pkl"


def _load_deployed(agent_id: str):
    p = _deployed_path(agent_id)
    if p.exists():
        with open(p, "rb") as fh:
            return pickle.load(fh)
    return None


def _save_deployed(a: Agent) -> None:
    with open(_deployed_path(a.id), "wb") as fh:
        pickle.dump(a, fh)


def load_deployed(agent_id: str) -> Agent | None:
    return _load_deployed(agent_id)


# ---------------------------------------------------------------------------- squad
SQUAD_FILE = STATE / "squad.json"
MAX_CHANGES_PER_DAY = 2
REPLACE_MARGIN = 100.0          # a newcomer must beat the weakest member's fitness by this much


def _candidates() -> list[dict]:
    """Top agents by fitness, at most one per near-identical genome."""
    from .evolve import hall_of_fame
    out, seen = [], set()
    for r in hall_of_fame(40):
        if r["fitness"] < -1e5 or not (STATE / "agents" / f"{r['id']}.pkl").exists():
            continue
        g = r["genome"]
        sig = (g["symbol"], g["direction"], round(g["stop_atr"], 1), round(g["rr"], 1), g["model"])
        from .evolve import behavior_sig
        if sig not in seen and behavior_sig(r) not in seen:
            seen.add(sig)
            seen.add(behavior_sig(r))
            out.append(r)
    return out


def squad_ids() -> list[str]:
    """The current squad. Membership is sticky so forward evidence can build up on each
    agent; it only changes in update_squad(), once per end-of-day review."""
    import json
    try:
        ids = json.loads(SQUAD_FILE.read_text())["members"]
    except Exception:
        ids = []
    if not ids:                       # first run: take the best candidates
        ids = [r["id"] for r in _candidates()[:SQUAD_SIZE]]
    return ids


def update_squad() -> dict:
    """Fill empty seats with the best newcomers, and let at most MAX_CHANGES_PER_DAY clearly
    better newcomers replace the weakest members. Members with forward history are never
    pruned from disk (evolve._prune keeps every agent that has a ledger)."""
    import json
    from .evolve import load_reports
    reports = load_reports()
    members = squad_ids()               # members survive a re-score; their ledgers stay valid
    newcomers = [r for r in _candidates() if r["id"] not in members]
    changes = []
    while len(members) < SQUAD_SIZE and newcomers:
        members.append(newcomers.pop(0)["id"])
        changes.append(("added", members[-1]))
    swaps = 0
    while newcomers and swaps < MAX_CHANGES_PER_DAY:
        fit = lambda m: reports[m]["fitness"] if m in reports else float("inf")  # unscored: keep
        weakest = min(members, key=fit)
        best = newcomers[0]
        if best["fitness"] <= fit(weakest) + REPLACE_MARGIN:
            break
        members[members.index(weakest)] = best["id"]
        newcomers.pop(0)
        changes.append(("replaced", weakest, best["id"]))
        swaps += 1
    SQUAD_FILE.write_text(json.dumps({"members": members, "last_changes": changes}, indent=1))
    return {"members": members, "changes": changes}


def advance_squad(workers: int | None = None) -> list[dict]:
    update_squad()
    ids = squad_ids()
    if not ids:
        return []
    workers = workers or min(6, RESEARCH.workers)
    out = []
    with ProcessPoolExecutor(min(workers, len(ids)), mp_context=_SPAWN) as ex:
        futs = {aid: ex.submit(advance_agent, aid) for aid in ids}
        for aid, f in futs.items():
            try:                        # one broken agent must not stop the others
                out.append(f.result())
            except Exception as exc:
                log.exception("forward test failed for %s", aid)
                out.append({"id": aid, "error": f"{type(exc).__name__}: {exc}"})
    return out


# ---------------------------------------------------------------------------- summaries
def _clock(minute: int) -> str:
    t = 9 * 60 + 30 + int(minute)
    return f"{t // 60}:{t % 60:02d}"


def trade_log(agent_id: str, real: dict | None = None) -> list[dict]:
    """Every paper trade this agent took on real futures days, with entry and exit times and
    prices. Rebuilt from the ledger and the real bars, so older trades get full detail too."""
    from .config import CONTRACTS, SLIPPAGE_TICKS
    lg = load_ledger(agent_id)
    if lg is None or not lg.days:
        return []
    agent = load_deployed(agent_id)
    if agent is None:
        try:
            from .evolve import load_agent
            agent = load_agent(agent_id)
        except Exception:
            return []
    g = agent.g
    real = real if real is not None else real_grids()
    grid = real.get(g.symbol)
    spec = CONTRACTS[g.symbol]
    slip = SLIPPAGE_TICKS * spec.tick
    out = None
    pos = {}
    if grid is not None and len(grid) > 1:
        _, atr = F.compute(grid)
        out = bracket_outcomes(grid, atr, g.stop_atr, g.rr, g.hold)
        pos = {str(dy): i for i, dy in enumerate(grid.days)}
    rows = []
    for day in lg.days:
        objs = {t.t: t for t in day.get("trade_objs", [])}
        for tk in day.get("trades", []):
            t = objs.get(tk["t"])
            d = 1 if tk["side"] == "long" else -1
            row = {"agent": agent_id, "symbol": g.symbol, "day": day["day"],
                   "entry_time": _clock(tk["t"] + 1), "side": tk["side"],
                   "usd": tk["usd"], "pnl_1lot": tk["pnl_1lot"],
                   "contracts": int(round(tk["usd"] / tk["pnl_1lot"])) if abs(tk["pnl_1lot"]) > 1e-9 else 1,
                   "pred_r": tk.get("pred_r"), "reason": tk.get("ctx", [])}
            row["taken"] = row["contracts"] != 0
            if not row["taken"]:
                row["note"] = "not taken: even one contract would risk more than the agent's limits allow"
            if t is not None:
                r = t.pnl / t.risk if t.risk else 0.0
                row["r"] = round(r, 2)
                row["how"] = "target" if r >= 0.9 * g.rr else ("stop" if r <= -0.9 else "time")
            i = pos.get(day["day"])
            if out is not None and i is not None and tk["t"] + 1 < grid.o.shape[1]:
                entry = float(grid.o[i, tk["t"] + 1]) + d * slip
                pts = (tk["pnl_1lot"] + spec.commission_rt) / spec.dollars_per_point
                ex_t = int(out.exit_t[d][i, tk["t"]])
                row.update({"entry_min": tk["t"] + 1, "exit_min": ex_t, "exit_time": _clock(ex_t + 1),
                            "entry_px": round(entry, 2), "exit_px": round(entry + d * pts, 2)})
            rows.append(row)
    return rows


def all_trades() -> dict:
    """Trade log for the whole squad, newest first, plus the days that have bars to chart."""
    real = real_grids()
    rows = []
    for aid in squad_ids():
        try:
            rows += trade_log(aid, real)
        except Exception as exc:                 # one bad ledger must not hide the rest
            log.warning("trade log for %s failed: %s", aid, exc)
    rows.sort(key=lambda r: (r["day"], r.get("entry_min", 0)), reverse=True)
    days = {s: [str(d) for d in g.days][::-1] for s, g in real.items()}
    return {"trades": rows, "days": days}


def summary(agent_id: str) -> dict | None:
    lg = load_ledger(agent_id)
    if lg is None or not lg.days:
        return None
    days = [d["trade_objs"] for d in lg.days]
    rnd = [d["random_trades"] for d in lg.days]
    attempts = list(lg.attempts)
    cur = None
    if lg.account is not None:
        cur = _summarise(lg.account, lg.account_start, lg.days[-1]["day"])
        cur["balance"] = round(lg.account.balance, 2)
        cur["floor"] = round(lg.account.floor, 2)
        cur["active"] = lg.account.active
        if not lg.account.active:
            attempts = attempts + [cur]
    finished = [a for a in attempts]
    passed = [a for a in finished if a["result"] in ("funded", "blown_funded", "done")]
    return {
        "id": agent_id,
        "days": len(lg.days),
        "first_day": lg.days[0]["day"],
        "last_day": lg.days[-1]["day"],
        "stats": trade_stats(days),
        "random_stats": trade_stats(rnd),
        "attempts_finished": len(finished),
        "attempts_passed": len(passed),
        "payouts": sum(len(a["payouts"]) for a in finished) + (len(cur["payouts"]) if cur and cur.get("active") else 0),
        "current": cur,
        "history": attempts[-10:],
        "equity": lg.equity[-250:],
        "daily": [(d["day"], d["pnl_1lot"], d["random_pnl_1lot"], len(d["trades"])) for d in lg.days][-250:],
        "recent_trades": [dict(day=d["day"], **t) for d in lg.days[-5:] for t in d["trades"]][-25:],
        "refits": lg.refits,
        "lessons": lg.lessons,
    }


def gate_check(report: dict, fwd: dict | None) -> list[dict]:
    """The checklist a champion must clear before real orders are possible."""
    h = report["holdout"]
    checks = [
        ("Enough holdout trades to judge", h["stats"]["trades"] >= GATE.min_holdout_trades,
         f"{h['stats']['trades']} of {GATE.min_holdout_trades}"),
        ("Holdout expectancy > 0 with p < 0.05", h["stats"]["p_value"] < GATE.max_holdout_pvalue
         and h["stats"]["per_trade"] > 0, f"${h['stats']['per_trade']:+.2f}/trade, p={h['stats']['p_value']:.3f}"),
        ("Holdout pass rate beats random entries by 10+ pts", h["edge_pp"] >= GATE.min_edge_over_random_pp,
         f"{100 * h['prop']['pass_rate']:.0f}% vs {100 * h['random_prop']['pass_rate']:.0f}% random"),
        ("Positive expected $ per attempt on holdout", h["prop"]["ev_per_attempt"] > GATE.min_ev_per_attempt,
         f"${h['prop']['ev_per_attempt']:+.0f}"),
    ]
    fd = fwd["days"] if fwd else 0
    fexp = fwd["stats"]["per_trade"] if fwd else 0.0
    checks += [
        (f"{GATE.min_forward_days}+ real futures days traded on paper", fd >= GATE.min_forward_days,
         f"{fd} of {GATE.min_forward_days}"),
    ]
    ftr = fwd["stats"]["trades"] if fwd else 0
    fp = fwd["stats"]["p_value"] if fwd else 1.0
    frnd = fwd["random_stats"]["per_trade"] if fwd else 0.0
    checks += [
        (f"{GATE.min_forward_trades}+ paper trades on those real days", ftr >= GATE.min_forward_trades,
         f"{ftr} of {GATE.min_forward_trades}"),
        (f"Profitable on real days with p < {GATE.max_forward_pvalue:.2f}",
         ftr >= GATE.min_forward_trades and fexp > GATE.min_forward_expectancy and fp < GATE.max_forward_pvalue,
         f"${fexp:+.2f}/trade, p={fp:.2f}"),
        ("Beats its random twin on the same real days", ftr > 0 and fexp > frnd,
         f"${fexp:+.2f} vs ${frnd:+.2f} per trade"),
    ]
    return [{"check": c, "ok": bool(ok), "detail": d} for c, ok, d in checks]


def live_candidate() -> tuple[str | None, list]:
    """First squad agent that clears every gate, else None and the best one's checklist."""
    from .evolve import load_reports
    reports = load_reports()
    best = None
    for aid in squad_ids():
        chk = gate_check(reports[aid], summary(aid))
        if all(c["ok"] for c in chk):
            return aid, chk
        if best is None:
            best = chk
    return None, best or []


if __name__ == "__main__":
    # Run through the importable module so pickled ledgers name autobot.forward, not __main__.
    import json as _json
    import autobot.forward as _fwd
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    print(_json.dumps(_fwd.advance_squad(), indent=1))
