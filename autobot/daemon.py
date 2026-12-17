"""The always-on loop. Start it once (scripts/start_bot.ps1) and leave it.

    trading day 09:25-16:00 ET   session: the best agent per symbol trades minute by minute
                                 (paper unless every live condition holds); research keeps
                                 evolving in a separate process at the same time
    trading day after 16:10 ET   end of day: pull the day's real MES/MNQ bars, forward-test the
                                 squad on them, refit with the new mistakes, write the journal
    every other hour             research: evolve the population, generation after generation

Every step is wrapped so one failure is logged to the dashboard and the loop carries on.
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import threading
import time
import traceback
from datetime import date, datetime, timedelta
from logging.handlers import RotatingFileHandler
from zoneinfo import ZoneInfo

import pandas as pd

from .config import CONTRACTS, ET, STATE

TZ = ZoneInfo(ET)
STATUS = STATE / "daemon_status.json"
log = logging.getLogger("autobot")


# ------------------------------------------------------------------------------ calendar
def is_session_day(d: date) -> bool:
    if d.weekday() >= 5:
        return False
    from pandas.tseries.holiday import (GoodFriday, USLaborDay, USMartinLutherKingJr, USMemorialDay,
                                        USPresidentsDay, USThanksgivingDay, nearest_workday)
    s, e = pd.Timestamp(d.year, 1, 1), pd.Timestamp(d.year, 12, 31)
    closed = set()
    for rule in (USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay, USLaborDay,
                 USThanksgivingDay):
        closed.update(x.date() for x in rule.dates(s, e))
    for m, dd in ((1, 1), (6, 19), (7, 4), (12, 25)):
        closed.add(nearest_workday(pd.Timestamp(d.year, m, dd)).date())
    return d not in closed


def is_early_close(d: date) -> bool:
    """NYSE 1:00 PM closes: July 3 (when a weekday before the 4th), day after Thanksgiving,
    Christmas Eve. Tradeify flat-by is 12:59 PM ET on these days; we flatten at 12:55."""
    if not is_session_day(d):
        return False
    if d.month == 11 and d.weekday() == 4 and 22 <= d.day - 1 <= 28 and date(d.year, 11, d.day - 1).weekday() == 3:
        return True
    if d.month == 12 and d.day == 24:
        return True
    return d.month == 7 and d.day == 3


def session_close(d: date) -> datetime:
    return _at(d, 13, 0) if is_early_close(d) else _at(d, 16, 0)


def _at(d: date, hh: int, mm: int) -> datetime:
    return datetime(d.year, d.month, d.day, hh, mm, tzinfo=TZ)


def next_session_start(now: datetime) -> datetime:
    d = now.date()
    for _ in range(10):
        if is_session_day(d) and _at(d, 9, 25) > now:
            return _at(d, 9, 25)
        d += timedelta(days=1)
    return now + timedelta(hours=12)


# ------------------------------------------------------------------------------ status
class Status:
    def __init__(self):
        try:
            self.s = json.loads(STATUS.read_text())
        except Exception:
            self.s = {}
        self.s.update({"pid": os.getpid(), "started": datetime.now(TZ).isoformat(timespec="seconds")})
        self.s.setdefault("errors", [])
        self.write()

    def set(self, **kw):
        self.s.update(kw)
        self.s["heartbeat"] = datetime.now(TZ).isoformat(timespec="seconds")
        self.write()

    def error(self, where: str, exc: BaseException):
        self.s["errors"] = (self.s["errors"] + [{
            "time": datetime.now(TZ).isoformat(timespec="seconds"), "where": where,
            "error": f"{type(exc).__name__}: {exc}"}])[-20:]
        log.error("%s failed: %s\n%s", where, exc, traceback.format_exc())
        self.write()

    def write(self):
        tmp = STATUS.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.s, indent=1, default=str))
        os.replace(tmp, STATUS)


def _refresh_dashboard(st: Status):
    try:
        from .report import build
        build()
    except Exception as exc:
        st.error("dashboard", exc)


# ------------------------------------------------------------------------------ research
def _research_until(deadline_ts: float):
    """Runs in a child process: generation after generation until the deadline."""
    _setup_logging("research")
    from .evolve import run_generation
    from .report import build
    while time.time() < deadline_ts - 240:      # a generation takes a few minutes
        try:
            e = run_generation(deadline=deadline_ts)
            if e:
                logging.getLogger("autobot").info("gen %s best %.0f", e["gen"], e["best_fitness"])
            build()
        except Exception:
            logging.getLogger("autobot").exception("research generation failed")
            time.sleep(60)


def research(st: Status, until: datetime) -> mp.Process:
    st.set(phase="research", phase_until=until.isoformat(timespec="minutes"))
    p = mp.get_context("spawn").Process(target=_research_until, args=(until.timestamp(),), daemon=False)
    p.start()
    return p


# ------------------------------------------------------------------------------ session
def session(st: Status, close: datetime) -> None:
    from .evolve import load_reports
    from .forward import live_candidate, load_deployed, squad_ids
    from .live import Runner, choose_broker_and_feed
    from .config import load_live_settings

    cand, _ = live_candidate()
    reports = load_reports()
    agents = {}
    pick = [cand] if cand else []
    pick += _by_evidence(squad_ids())
    for aid in pick:
        a = load_deployed(aid)
        if a is None or a.g.symbol in agents:
            continue
        agents[a.g.symbol] = a
    if not agents:
        st.set(phase="session_idle", note="no deployed agents yet; waiting for the forward test")
        return
    broker, feed, why = choose_broker_and_feed(champion_ok=cand is not None)
    if broker.real:
        agents = {s: a for s, a in agents.items() if a.id == cand}
    st.set(phase="session", mode=("LIVE" if broker.real else "PAPER"), mode_reason=why,
           session_agents={s: a.id for s, a in agents.items()})
    if feed is None:
        st.set(phase="session_idle", note="no real-time feed available; end-of-day forward test will cover today")
        return
    flat_bar = (12 * 60 + 55 - 9 * 60 - 30 - 1) if close.hour == 13 else None
    acct = _load_session_account(broker.real, next(iter(agents.values())).g.risk())
    runner = Runner(agents, feed, broker, load_live_settings(), account=acct,
                    **({"flat_bar": flat_bar} if flat_bar else {}))
    while datetime.now(TZ) < close:
        try:
            runner.step()
        except Exception as exc:
            st.error("session step", exc)
            time.sleep(30)
        st.set(phase="session")
        time.sleep(20 if feed.realtime else 60)
    for sym in list(broker.open):
        try:
            last = runner.last_close.get(sym, broker.open[sym].entry_ref)
            fill = broker.flatten(sym, last, 389, "session_end")
            if fill and fill.get("pnl") is not None:
                acct.balance += fill["pnl"]
                acct.day_pnl += fill["pnl"]
        except Exception as exc:
            st.error("flatten at close", exc)
    acct.end_day()                      # trails the floor exactly as Tradeify does at the close
    _save_session_account(broker.real, acct)


def _acct_path(real: bool):
    return STATE / ("live_account.pkl" if real else "paper_session_account.pkl")


def _load_session_account(real: bool, risk):
    """The session account carries over day to day (balance, trailing floor, eval/funded
    phase), so sizing always respects the real room to the floor. A finished account
    (blown, timed out) is replaced by a fresh $50K evaluation."""
    import pickle
    from .prop import Account
    try:
        with open(_acct_path(real), "rb") as fh:
            a = pickle.load(fh)
        if a.active:
            a.risk = risk
            return a
    except Exception:
        pass
    return Account(risk=risk)


def _save_session_account(real: bool, acct) -> None:
    import pickle
    with open(_acct_path(real), "wb") as fh:
        pickle.dump(acct, fh)


def _by_evidence(ids: list[str]) -> list[str]:
    """Squad agents ordered by real-day evidence: per-trade t-statistic on the real futures
    days they paper-traded (needs 5+ trades), then trade count. The live session takes the
    first agent per symbol from this order, instead of whichever was listed first."""
    from .forward import summary
    def key(aid):
        s = summary(aid)
        if not s or s["stats"]["trades"] < 5:
            return (0, -9.0, 0)
        return (1, s["stats"]["t_stat"], s["stats"]["trades"])
    return sorted(ids, key=key, reverse=True)


# ------------------------------------------------------------------------------ end of day
def end_of_day(st: Status, day: date) -> None:
    from .data import pull_yahoo
    from .forward import advance_squad
    from .report import _load, DASH, write_journal
    st.set(phase="end_of_day")
    before = {"lessons": [l["rule"] for l in _load(DASH, {}).get("common_lessons", [])]}
    new = {}
    try:
        new = pull_yahoo(days_back=29)   # Yahoo keeps 30 days of 1-minute bars
    except Exception as exc:
        st.error("pull real bars", exc)
    try:
        advance_squad()
    except Exception as exc:
        st.error("forward test", exc)
    gens_today = st.s.get("gens_since_eod", 0)
    try:
        write_journal(day.isoformat(), new, [], gens_today, before)
    except Exception as exc:
        st.error("journal", exc)
    st.set(last_eod=day.isoformat(), gens_since_eod=0)


# ------------------------------------------------------------------------------ main loop
def _setup_logging(name: str = "daemon"):
    h = RotatingFileHandler(STATE / f"{name}.log", maxBytes=5_000_000, backupCount=3)
    logging.basicConfig(level=logging.INFO, handlers=[h, logging.StreamHandler()],
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)


_LOCK_HANDLE = None


def single_instance() -> bool:
    """Hold an exclusive OS lock for the life of the process. Two daemons on the same state
    would corrupt research files and, once live, double every order, so a second copy
    (from the watchdog, a manual start, anything) exits immediately. The OS releases the
    lock if the process dies, so a crash never blocks the next start."""
    global _LOCK_HANDLE
    fh = open(STATE / "daemon.lock", "a+")
    try:
        if os.name == "nt":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return False
    _LOCK_HANDLE = fh
    return True


def main():
    _setup_logging()
    if not single_instance():
        log.warning("another autobot daemon already holds %s; this copy exits (pid %s)",
                    STATE / "daemon.lock", os.getpid())
        return
    st = Status()
    log.info("autobot daemon started (pid %s)", os.getpid())
    proc: mp.Process | None = None
    bf: threading.Thread | None = None
    while True:
        now = datetime.now(TZ)
        today = now.date()
        try:
            st.set(gens_total=_gens())
            session_day = is_session_day(today)
            open_, close = _at(today, 9, 25), session_close(today)
            if session_day and st.s.get("last_eod") != today.isoformat() and now >= close + timedelta(minutes=10):
                if proc and proc.is_alive():
                    proc.terminate()
                    proc.join(30)
                end_of_day(st, today)
                _refresh_dashboard(st)
                continue
            if session_day and open_ <= now < close:
                if not (proc and proc.is_alive()):
                    proc = research(st, close)      # research keeps going during the session
                session(st, close)
                _refresh_dashboard(st)
                if datetime.now(TZ) < close:    # idle session (no agents or no feed): don't spin
                    time.sleep(300)
                continue
            # once a day, extend research history in the background (network-bound, polite)
            if st.s.get("last_backfill") != today.isoformat() and not (bf and bf.is_alive()):
                bf = threading.Thread(target=_backfill, args=(st, today), daemon=True)
                bf.start()
            # off hours: research until the next scheduled event
            nxt = next_session_start(now)
            eod_at = close + timedelta(minutes=10)
            if session_day and now < eod_at and now >= close:
                nxt = eod_at
            if not (proc and proc.is_alive()):
                proc = research(st, nxt)
            st.set(phase="research", phase_until=nxt.isoformat(timespec="minutes"))
            _refresh_dashboard(st)
            time.sleep(120)
        except KeyboardInterrupt:
            if proc and proc.is_alive():
                proc.terminate()
            break
        except Exception as exc:
            st.error("main loop", exc)
            time.sleep(60)


def _backfill(st: Status, day: date) -> None:
    try:
        from .history import backfill_some, maybe_advance_epoch, pending_days
        from .data import data_status
        res = backfill_some()
        proxy_days = {s: v["proxy_days"] for s, v in data_status().items()}
        finished = all(r["tried"] == 0 for r in res.values())
        advanced = maybe_advance_epoch(proxy_days, force=finished)
        for s, n in pending_days().items():
            res[s]["waiting_for_batch"] = n
        st.set(last_backfill=day.isoformat(), history=res, history_advanced=advanced)
        log.info("history backfill: %s", res)
    except Exception as exc:
        st.error("history backfill", exc)


def _gens() -> int:
    try:
        return len(json.loads((STATE / "history.json").read_text()))
    except Exception:
        return 0


if __name__ == "__main__":
    mp.freeze_support()
    main()
