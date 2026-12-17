"""Builds dashboard.json in the state folder (LOCALAPPDATA/autobot/state) and the nightly journal.

Everything the dashboard shows comes from here, computed from the files the research,
forward test and live runner write. Nothing in this module trades or trains.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

from .config import ET, GATE, RULES, STATE, UNVERIFIED_RULES, load_live_settings, kill_switch_on
from .data import data_status
from .evolve import HIST_FILE, evaluated_count, hall_of_fame, load_reports
from .forward import gate_check, squad_ids, summary

log = logging.getLogger("autobot.report")
DASH = STATE / "dashboard.json"
TRADES = STATE / "trades.json"
STATUS = STATE / "daemon_status.json"
JOURNAL = STATE / "journal"


def _load(p, default):
    try:
        return json.loads(p.read_text())
    except Exception:
        return default


def _slim(r: dict) -> dict:
    v, h = r["valid"], r["holdout"]
    return {
        "id": r["id"], "describe": r["describe"], "genome": r["genome"], "fitness": r["fitness"],
        "born": r.get("born"), "n_gates": r.get("n_gates", 0),
        "valid": {"pass": v["prop"]["pass_rate"], "random_pass": v["random_prop"]["pass_rate"],
                  "edge_pp": v["edge_pp"], "ev": v["prop"]["ev_per_attempt"],
                  "trades": v["stats"]["trades"], "per_trade": v["stats"]["per_trade"],
                  "p": v["stats"]["p_value"], "payouts_per_pass": v["prop"]["payouts_per_pass"],
                  "blow": v["prop"]["blow_rate"], "timeout": v["prop"]["timeout_rate"],
                  "from": v["from"], "to": v["to"]},
        "holdout": {"pass": h["prop"]["pass_rate"], "random_pass": h["random_prop"]["pass_rate"],
                    "edge_pp": h["edge_pp"], "ev": h["prop"]["ev_per_attempt"],
                    "trades": h["stats"]["trades"], "per_trade": h["stats"]["per_trade"],
                    "p": h["stats"]["p_value"], "win_rate": h["stats"]["win_rate"],
                    "payouts_per_pass": h["prop"]["payouts_per_pass"],
                    "payout_usd_per_pass": h["prop"]["payout_usd_per_pass"],
                    "median_days_to_pass": h["prop"]["median_days_to_pass"],
                    "blow": h["prop"]["blow_rate"], "timeout": h["prop"]["timeout_rate"],
                    "microscalp": h["stats"]["microscalp_share"],
                    "curve": list(np.cumsum(h.get("daily_pnl_1lot", [])).round(2)),
                    "from": h["from"], "to": h["to"]},
        "importances": r.get("importances", []),
        "lessons": r.get("lessons", [])[:6],
    }


def _insights(reports: list[dict]) -> list[str]:
    """What separates the best agents from everything evolution has tried."""
    ok = [r for r in reports if r["fitness"] > -1e5]
    if len(ok) < 12:
        return ["Too few agents evaluated yet to say what the best ones have in common."]
    ok.sort(key=lambda r: -r["fitness"])
    top = ok[: max(5, len(ok) // 5)]
    out = []

    def share(rs, key, val):
        return np.mean([r["genome"][key] == val for r in rs])

    for key, vals in (("symbol", ["MES", "MNQ"]), ("direction", ["both", "long", "short"]),
                      ("model", ["hgb", "ridge"])):
        for val in vals:
            a, b = share(top, key, val), share(ok, key, val)
            if abs(a - b) >= 0.2:
                out.append(f"{a:.0%} of the top agents use {key} = {val} (vs {b:.0%} of all {len(ok)} tried)")
    for key, unit in (("stop_atr", "ATR stop"), ("rr", "R target"), ("hold", "minute max hold"),
                      ("select_pct", "% of setups taken"), ("contracts", "micros"),
                      ("max_trades", "trades/day cap")):
        a = np.median([r["genome"][key] for r in top])
        b = np.median([r["genome"][key] for r in ok])
        if b and abs(a - b) / abs(b) > 0.25:
            out.append(f"Top agents prefer a {a:.2g} {unit} (all agents: {b:.2g})")
    g_top = Counter(g for r in top for g in r["genome"]["groups"])
    g_all = Counter(g for r in ok for g in r["genome"]["groups"])
    for g in g_all:
        a, b = g_top[g] / len(top), g_all[g] / len(ok)
        if abs(a - b) >= 0.25:
            verb = "watch" if a > b else "ignore"
            out.append(f"The best agents tend to {verb} {g} features ({a:.0%} of top vs {b:.0%} overall)")
    t0 = np.median([r["genome"]["start_min"] for r in top])
    t1 = np.median([r["genome"]["end_min"] for r in top])
    out.append(f"Typical trading window of the top agents: {_clock(int(t0))} to {_clock(int(t1))} ET")
    return out[:10]


def _common_lessons(reports: list[dict], n_top: int = 30) -> list[dict]:
    top = sorted([r for r in reports if r["fitness"] > -1e5], key=lambda r: -r["fitness"])[:n_top]
    c = Counter()
    ev = {}
    for r in top:
        for l in r.get("lessons", []):
            c[l["rule"]] += 1
            ev.setdefault(l["rule"], []).append(l["avg_r"])
    return [{"rule": k, "agents": v, "of": len(top), "avg_r": round(float(np.mean(ev[k])), 2)}
            for k, v in c.most_common(12)]


def _clock(m: int) -> str:
    t = 9 * 60 + 30 + m
    return f"{t // 60}:{t % 60:02d}"


def _verdict(squad: list[dict], champion_live: bool, gens: int) -> dict:
    if champion_live:
        return {"level": "green", "headline": "An agent has cleared every gate",
                "detail": "It is eligible for live orders. Real orders also need AUTOBOT_LIVE=true and "
                          "credentials in .env; without them it keeps trading on paper."}
    if not squad:
        return {"level": "amber", "headline": "Research is starting",
                "detail": "No agent has been evaluated far enough to forward test yet."}
    best = max(squad, key=lambda s: (s["holdout"]["edge_pp"], s["holdout"]["ev"]))
    fwd = best.get("forward") or {}
    fdays = fwd.get("days", 0)
    if best["holdout"]["p"] < 0.05 and best["holdout"]["edge_pp"] >= GATE.min_edge_over_random_pp:
        return {"level": "amber", "headline": "A promising agent is being forward tested",
                "detail": f"Agent {best['id']} beats random entries on data it never trained on "
                          f"({100 * best['holdout']['pass']:.0f}% vs {100 * best['holdout']['random_pass']:.0f}% pass rate). "
                          f"It has {fdays} of {GATE.min_forward_days} real futures days on paper so far."}
    return {"level": "red", "headline": "No agent has shown a real edge yet",
            "detail": f"After {gens} generations, no agent beats random entries convincingly on data it "
                      "never trained on. The bot keeps trading on paper and learning. It will not "
                      "touch real money until one clears every gate. Honest pass rates are below."}


def build() -> dict:
    reports = load_reports()
    hist = _load(HIST_FILE, [])
    status = _load(STATUS, {})
    ids = squad_ids()
    squad = []
    champion_live = False
    for aid in ids:
        if aid not in reports:
            continue
        s = _slim(reports[aid])
        f = summary(aid)
        s["forward"] = f
        s["gates"] = gate_check(reports[aid], f)
        s["cleared"] = all(c["ok"] for c in s["gates"])
        champion_live |= s["cleared"]
        squad.append(s)
    lb = [_slim(r) for r in hall_of_fame(20)]
    settings = load_live_settings()
    needs = []
    if not settings.enabled:
        needs.append({"what": "Nothing right now", "why": "The bot trades on paper until an agent clears every "
                      "gate. When one does, real orders need you to add Tradovate (or webhook) credentials "
                      "and AUTOBOT_LIVE=true to .env. That is the one step only you can do."})
    needs.append({"what": "Confirm the Tradeify numbers marked unverified",
                  "why": "Tradeify's help centre blocks automated reads, so these came from third-party "
                         "summaries. Wrong numbers mean wrong pass rates."})
    if kill_switch_on():
        needs.insert(0, {"what": "STOP_TRADING file is present", "why": "The bot will not trade until you delete it."})
    live = _load(STATE / "live_state.json", None)
    journal = []
    for p in sorted(JOURNAL.glob("*.json"))[-14:][::-1]:
        journal.append(_load(p, {}))
    all_reports = list(reports.values())
    state = {
        "updated": datetime.now(ZoneInfo(ET)).strftime("%Y-%m-%d %H:%M:%S ET"),
        "status": status,
        "mode": "LIVE" if (champion_live and settings.enabled) else "PAPER",
        "verdict": _verdict(squad, champion_live, len(hist)),
        "kpis": {
            "generations": len(hist),
            "agents_evaluated": evaluated_count(),
            "squad": len(squad),
            "forward_days": max([s["forward"]["days"] for s in squad if s.get("forward")] or [0]),
            "best_holdout_pass": max([s["holdout"]["pass"] for s in squad] or [0]),
            "best_holdout_random": next((s["holdout"]["random_pass"] for s in sorted(
                squad, key=lambda s: -s["holdout"]["pass"])), 0),
            "paper_attempts": sum((s["forward"] or {}).get("attempts_finished", 0) for s in squad),
            "paper_passes": sum((s["forward"] or {}).get("attempts_passed", 0) for s in squad),
            "paper_payouts": sum((s["forward"] or {}).get("payouts", 0) for s in squad),
        },
        "history": hist,
        "squad": squad,
        "leaderboard": lb,
        "insights": _insights(all_reports),
        "common_lessons": _common_lessons(all_reports),
        "live": live,
        "journal": journal,
        "data": data_status(),
        "needs_you": needs,
        "unverified": UNVERIFIED_RULES,
        "rules": {"target": RULES.profit_target, "drawdown": RULES.trailing_dd, "lock": RULES.lock_trigger,
                  "consistency": RULES.consistency_pct, "min_days": RULES.min_days,
                  "eval_fee": RULES.eval_fee, "payout_cap": RULES.flex_payout_cap,
                  "win_days": RULES.flex_win_days, "split": RULES.profit_split},
        "gate": GATE.__dict__,
    }
    try:                                          # the full trade log, served separately
        from .forward import all_trades
        tl = all_trades()
        t2 = TRADES.with_suffix(".tmp")
        t2.write_text(json.dumps(tl, default=float))
        os.replace(t2, TRADES)
        state["kpis"]["paper_trades_logged"] = len(tl["trades"])
    except Exception as exc:
        log.warning("trade log not written: %s", exc)
    tmp = DASH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, default=float))
    os.replace(tmp, DASH)
    return state


# ------------------------------------------------------------------------------ journal
def write_journal(day: str, new_days: dict, fwd_results: list, gens_run: int, before: dict) -> dict:
    """One entry per trading day: what happened, what changed, what it learned."""
    st = build()
    squad = st["squad"]
    lines = []
    for s in squad:
        f = s.get("forward")
        if not f or not f["daily"]:
            continue
        d, pnl, rnd, n = f["daily"][-1]
        cur = f.get("current") or {}
        lines.append({"agent": s["id"], "symbol": s["genome"]["symbol"], "day": d, "trades": n,
                      "pnl_1lot": pnl, "random_pnl_1lot": rnd,
                      "account": f"{cur.get('result', '?')} at ${cur.get('balance', 0):,.0f} "
                                 f"(floor ${cur.get('floor', 0):,.0f})"})
    prev_lessons = set(before.get("lessons", []))
    lessons_now = [l["rule"] for l in st["common_lessons"]]
    entry = {
        "date": day,
        "new_real_days": new_days,
        "generations_run": gens_run,
        "agents_evaluated": st["kpis"]["agents_evaluated"],
        "verdict": st["verdict"]["headline"],
        "squad_day": lines,
        "new_lessons": [l for l in lessons_now if l not in prev_lessons],
        "best_fitness": st["history"][-1]["best_fitness"] if st["history"] else None,
    }
    entry["narrative"] = narrate(entry)
    (JOURNAL / f"{day}.json").write_text(json.dumps(entry, indent=1, default=float))
    return entry


def narrate(entry: dict) -> str:
    """Plain-English review of the day. Uses Claude when credentials exist, else a template."""
    text = _template(entry)
    try:
        import anthropic
    except ImportError:
        return text
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        return text
    try:
        client = anthropic.Anthropic()
        resp = client.beta.messages.create(
            model="claude-opus-5-5",
            max_tokens=2000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": "low"},
            system=("You write a short nightly journal for an automated MES/MNQ futures paper-trading "
                    "research bot. Be plain, specific and honest. Never hype results, never give "
                    "investment advice, and always compare the agents against their random-entry twins. "
                    "Four to six sentences, no headings, no bullet points."),
            messages=[{"role": "user", "content": json.dumps(entry, default=float)}],
        )
        if resp.stop_reason == "refusal":
            return text
        out = "".join(b.text for b in resp.content if b.type == "text").strip()
        return out or text
    except Exception as exc:  # the journal must never break the bot
        log.warning("narrator unavailable: %s", exc)
        return text


def _template(e: dict) -> str:
    parts = [f"{e['date']}: {e['verdict']}."]
    for l in e["squad_day"]:
        cmp = "better than" if l["pnl_1lot"] > l["random_pnl_1lot"] else "worse than" \
            if l["pnl_1lot"] < l["random_pnl_1lot"] else "level with"
        parts.append(f"Agent {l['agent']} ({l['symbol']}) took {l['trades']} trade(s) on {l['day']} for "
                     f"${l['pnl_1lot']:+.0f} per micro, {cmp} its random twin (${l['random_pnl_1lot']:+.0f}); "
                     f"paper account {l['account']}.")
    if e["generations_run"]:
        parts.append(f"Research ran {e['generations_run']} generation(s); {e['agents_evaluated']} agents "
                     f"evaluated in total.")
    if e["new_lessons"]:
        parts.append("New lessons shared by top agents: " + "; ".join(e["new_lessons"][:3]) + ".")
    return " ".join(parts)
