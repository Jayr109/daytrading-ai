"""Guards for the autobot: no lookahead, pessimistic fills, Tradeify rules, train/serve parity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from autobot import features as F
from autobot.config import CONTRACTS, RULES, SLIPPAGE_TICKS
from autobot.data import N_MIN, DayGrid
from autobot.prop import Account, RiskPlan, pass_stats
from autobot.sim import FLAT_BAR, N_T, bracket_outcomes


def _grid(days=4, seed=0, symbol="MES", flat=False):
    rng = np.random.default_rng(seed)
    rows = []
    price = 5000.0
    for d in range(days):
        day = str(pd.bdate_range("2026-01-05", periods=days)[d].date())
        for m in range(N_MIN):
            step = 0.0 if flat else rng.normal(0, 0.75)
            o = price
            c = round((price + step) * 4) / 4
            h = max(o, c) + (0 if flat else abs(rng.normal(0, 0.5)))
            l = min(o, c) - (0 if flat else abs(rng.normal(0, 0.5)))
            rows.append((day, m, o, h, l, c))
            price = c
    df = pd.DataFrame(rows, columns=["day", "minute", "open", "high", "low", "close"])
    return DayGrid(df, symbol), df


# ----------------------------------------------------------------------------- lookahead
def test_features_never_see_future_bars():
    g, _ = _grid()
    X, atr = F.compute(g)
    t = 150
    g2, _ = _grid()
    rng = np.random.default_rng(99)
    for k in ("o", "h", "l", "c"):
        a = getattr(g2, k).copy()
        a[2, t + 1:] += rng.normal(0, 50, N_MIN - t - 1)     # scramble the rest of day 2
        a[3:] += 500                                         # and every later day
        setattr(g2, k, a)
    X2, atr2 = F.compute(g2)
    np.testing.assert_allclose(X[2, :t + 1], X2[2, :t + 1], atol=1e-5)
    np.testing.assert_allclose(X[:2], X2[:2], atol=1e-5)
    np.testing.assert_allclose(atr[2, :t + 1], atr2[2, :t + 1])


# ----------------------------------------------------------------------------- fills
def _one_day(bars):
    """bars: list of (o,h,l,c) for the first minutes; the rest of the day is flat at last close."""
    rows = []
    last = bars[-1][3]
    for m in range(N_MIN):
        o, h, l, c = bars[m] if m < len(bars) else (last, last, last, last)
        rows.append(("2026-02-02", m, o, h, l, c))
    df = pd.DataFrame(rows, columns=["day", "minute", "open", "high", "low", "close"])
    return DayGrid(df, "MES")


def test_stop_wins_when_bar_touches_both():
    g = _one_day([(100, 100, 100, 100), (100, 110, 90, 100)])
    atr = np.full((1, N_MIN), 2.0)                           # stop = 2 ATR = 4 pts, target 4 pts
    out = bracket_outcomes(g, atr, stop_atr=2.0, rr=1.0, hold=10)
    spec = CONTRACTS["MES"]
    slip = SLIPPAGE_TICKS * spec.tick
    entry = 100 + slip
    expected = (-(4.0) - slip) * spec.dollars_per_point - spec.commission_rt
    assert out.pnl[1][0, 0] == pytest.approx(expected)
    assert out.pnl[1][0, 0] == pytest.approx((entry - 4 - slip - entry) * 5 - spec.commission_rt)


def test_target_needs_trade_through():
    # long from 100.25: target 104.25 needs a high of 104.50; a high of exactly 104.25 is not enough
    g = _one_day([(100, 100, 100, 100), (100, 104.25, 99.5, 104), (104, 104.25, 103, 104)])
    atr = np.full((1, N_MIN), 2.0)
    out = bracket_outcomes(g, atr, stop_atr=2.0, rr=1.0, hold=2)
    spec = CONTRACTS["MES"]
    slip = SLIPPAGE_TICKS * spec.tick
    # no target, no stop -> time exit at close of bar 2 minus slippage
    assert out.pnl[1][0, 0] == pytest.approx((104 - slip - (100 + slip)) * 5 - spec.commission_rt)


def test_positions_are_flat_by_1555():
    g, _ = _grid(days=2, flat=True)
    atr = np.full((2, N_MIN), 1.0)
    out = bracket_outcomes(g, atr, stop_atr=50, rr=50, hold=120)
    assert out.exit_t[1].max() <= FLAT_BAR
    assert out.exit_t[-1].max() <= FLAT_BAR


def test_random_trading_loses_after_costs():
    g, _ = _grid(days=30, seed=3)
    X, atr = F.compute(g)
    out = bracket_outcomes(g, atr, stop_atr=1.5, rr=1.5, hold=30)
    rng = np.random.default_rng(1)
    d = rng.integers(0, 30, 3000)
    t = rng.integers(0, N_T, 3000)
    side = rng.choice([1, -1], 3000)
    pnl = np.array([out.pnl[s][i, j] for i, j, s in zip(d, t, side)])
    assert pnl.mean() < 0


# ----------------------------------------------------------------------------- Tradeify
def test_eod_trailing_floor_and_lock():
    a = Account(RiskPlan(contracts=1, risk_cap=1e9, daily_stop=1e9, daily_cap=1e9, buffer_frac=1.0))
    a.trade(1000, 1)
    a.end_day()
    assert a.floor == pytest.approx(RULES.start + 1000 - RULES.trailing_dd)
    a.trade(-500, 1)          # intraday dip does not move the floor
    a.end_day()
    assert a.floor == pytest.approx(RULES.start + 1000 - RULES.trailing_dd)
    a.trade(1700, 1)          # EOD 52,200 >= 52,100 -> floor locks at 50,100
    a.end_day()
    assert a.locked and a.floor == RULES.locked_floor


def test_intraday_breach_blows_eval():
    a = Account(RiskPlan(contracts=1, risk_cap=1e9, daily_stop=1e9, daily_cap=1e9, buffer_frac=1.0))
    a.trade(-2000, 1)
    assert a.phase == "blown_eval"


def test_consistency_blocks_pass_until_satisfied():
    a = Account(RiskPlan(contracts=1, risk_cap=1e9, daily_stop=1e9, daily_cap=1e9, buffer_frac=1.0))
    for pnl in (2000, 100, 100, 900):      # best day 2000 > 40% of 3100
        a.trade(pnl, 1)
        a.end_day()
    assert a.phase == "eval"
    for pnl in (700, 700, 700):
        a.trade(pnl, 1)
        a.end_day()
    assert a.phase == "funded"            # 5200 profit, best day 2000 <= 40%


def test_funded_flex_payout_cycle():
    a = Account(RiskPlan(contracts=1, risk_cap=1e9, daily_stop=1e9, daily_cap=1e9, buffer_frac=1.0))
    a.phase = "funded"
    for _ in range(5):
        a.trade(300, 1)
        a.end_day()
    assert len(a.payouts) == 1
    assert a.payouts[0] == pytest.approx(min(0.5 * 1500, RULES.flex_payout_cap))
    assert a.locked and a.floor == RULES.locked_floor
    assert a.win_days_cycle == 0


def test_daily_stop_and_sizing():
    a = Account(RiskPlan(contracts=5, risk_cap=150, daily_stop=300, daily_cap=1e9))
    assert a.size(50) == 3                 # risk cap 150 / 50
    assert a.size(400) == 0                # one contract would exceed the risk cap
    a.trade(-310 / 3, 50)
    assert not a.can_trade()


def test_pass_stats_shapes():
    days = [(np.array([200.0, -50.0]), np.array([60.0, 60.0])) for _ in range(30)]
    s = pass_stats(days, RiskPlan(contracts=1, risk_cap=100), n_paths=20)
    assert 0 <= s["pass_rate"] <= 1 and s["attempts"] == 20
    assert s["pass_rate"] == 1.0           # +$150/day never loses


# ----------------------------------------------------------------------------- live parity
class _ConstModel:
    def __init__(self, v):
        self.v = v

    def predict(self, X):
        return np.full(len(X), self.v)


def test_runner_matches_research_fills(tmp_path, monkeypatch):
    """The paper runner must produce the same per-contract result as the research simulator."""
    import autobot.live as live
    from autobot.agent import Agent, Genome

    g, df = _grid(days=3, seed=5)
    monkeypatch.setattr(live, "LIVE_STATE", tmp_path / "s.json")
    monkeypatch.setattr(live, "LIVE_LOG", tmp_path / "l.jsonl")
    monkeypatch.setattr(live, "KILL_SWITCH", tmp_path / "STOP")
    monkeypatch.setattr(live, "load_real", lambda s: df[df["day"] < "2026-01-07"].assign(source="t"))

    gen = Genome(symbol="MES", direction="long", stop_atr=1.5, rr=1.5, hold=20, start_min=30,
                 end_min=40, max_trades=1, gate_strength=0, contracts=1, risk_cap=1e9)
    agent = Agent(gen)
    agent.models = {1: _ConstModel(1.0)}
    agent.thr = 0.0

    class Feed(live.Feed):
        name, realtime = "test", False
        minute = 0

        def today_bars(self, symbol):
            d = df[(df["day"] == "2026-01-07") & (df["minute"] < self.minute)]
            return d[["minute", "open", "high", "low", "close"]].reset_index(drop=True)

    import datetime as dt
    feed = Feed()
    clock = lambda: dt.datetime(2026, 1, 7, 15, 0, tzinfo=live.TZ)
    s = live.load_live_settings()
    s.max_micros, s.hard_daily_stop = 1, 1e9
    r = live.Runner({"MES": agent}, feed, live.PaperBroker(), s, clock=clock)
    for m in range(1, 120):
        feed.minute = m
        r.step()
    fills = r.broker.fills
    assert len(fills) == 1
    X, atr = F.compute(g)
    out = bracket_outcomes(g, atr, gen.stop_atr, gen.rr, gen.hold)
    assert fills[0]["pnl"] == pytest.approx(out.pnl[1][2, 30], abs=0.01)


def test_kill_switch_halts(tmp_path, monkeypatch):
    import autobot.live as live
    monkeypatch.setattr(live, "KILL_SWITCH", tmp_path / "STOP")
    monkeypatch.setattr(live, "LIVE_LOG", tmp_path / "l.jsonl")
    monkeypatch.setattr(live, "LIVE_STATE", tmp_path / "s.json")
    monkeypatch.setattr(live, "load_real", lambda s: pd.DataFrame(columns=["day", "minute", "open", "high", "low", "close"]))
    (tmp_path / "STOP").write_text("")

    class Empty(live.Feed):
        def today_bars(self, symbol):
            return pd.DataFrame(columns=["minute", "open", "high", "low", "close"])

    from autobot.agent import Agent, Genome
    r = live.Runner({"MES": Agent(Genome())}, Empty(), live.PaperBroker(), live.load_live_settings())
    r.step()
    assert r.halted


def test_only_one_daemon_can_run(tmp_path):
    """A second daemon on the same state must refuse to start (no double research or orders)."""
    import os
    import subprocess
    import sys
    env = {**os.environ, "AUTOBOT_STATE": str(tmp_path)}
    hold = subprocess.Popen([sys.executable, "-c",
                             "import time; from autobot.daemon import single_instance; "
                             "print(single_instance(), flush=True); time.sleep(30)"],
                            env=env, stdout=subprocess.PIPE, text=True)
    try:
        assert hold.stdout.readline().strip() == "True"
        second = subprocess.run([sys.executable, "-c",
                                 "from autobot.daemon import single_instance; print(single_instance())"],
                                env=env, capture_output=True, text=True, timeout=60)
        assert second.stdout.strip() == "False"
    finally:
        hold.kill()


def test_runner_matches_research_on_a_multi_trade_day(tmp_path, monkeypatch):
    """Several trades in one day with a cooldown: the live runner must take exactly the
    trades research takes (same timing after each exit, same results)."""
    import datetime as dt
    import autobot.live as live
    from autobot.agent import Agent, Genome, build_segment

    g, df = _grid(days=3, seed=11)
    monkeypatch.setattr(live, "LIVE_STATE", tmp_path / "s.json")
    monkeypatch.setattr(live, "LIVE_LOG", tmp_path / "l.jsonl")
    monkeypatch.setattr(live, "KILL_SWITCH", tmp_path / "STOP")
    monkeypatch.setattr(live, "load_real", lambda s: df[df["day"] < g.days[2]].assign(source="t"))

    gen = Genome(symbol="MES", direction="long", stop_atr=0.8, rr=1.0, hold=8, cooldown=7,
                 start_min=20, end_min=200, max_trades=6, gate_strength=0, contracts=1,
                 risk_cap=1e9, daily_stop=1e9, daily_cap=1e9)
    agent = Agent(gen)
    agent.models = {1: _ConstModel(1.0)}
    agent.thr = 0.0

    X, atr = F.compute(g)
    out = bracket_outcomes(g, atr, gen.stop_atr, gen.rr, gen.hold)
    seg = build_segment(X, out, np.array([2]), g.days)
    research = agent.trade(seg, agent.predict(seg))[0]
    assert len(research) >= 3                      # the scenario really has several trades

    class Feed(live.Feed):
        name, realtime = "test", False
        minute = 0

        def today_bars(self, symbol):
            d = df[(df["day"] == g.days[2]) & (df["minute"] < self.minute)]
            return d[["minute", "open", "high", "low", "close"]].reset_index(drop=True)

    feed = Feed()
    y, m, d = map(int, str(g.days[2]).split("-"))
    s = live.load_live_settings()
    s.max_micros, s.hard_daily_stop = 1, 1e9
    r = live.Runner({"MES": agent}, feed, live.PaperBroker(), s,
                    account=live.Account(risk=gen.risk()),
                    clock=lambda: dt.datetime(y, m, d, 15, 0, tzinfo=live.TZ))
    for minute in range(1, 300):
        feed.minute = minute
        r.step()
    assert len(r.broker.fills) == len(research)
    for fill, t in zip(r.broker.fills, research):
        assert fill["pnl"] == pytest.approx(t.pnl, abs=0.01)


# ----------------------------------------------------------------------------- new data
def _pair(days=4, seed=21):
    """Two correlated synthetic indices plus overnight summaries, like MES/MNQ."""
    ga, dfa = _grid(days=days, seed=seed, symbol="MES")
    gb, dfb = _grid(days=days, seed=seed + 1, symbol="MNQ")
    on = pd.DataFrame({"day": [str(d) for d in ga.days],
                       "on_open": ga.o[:, 0] - 3, "on_high": ga.o[:, 0] + 6,
                       "on_low": ga.o[:, 0] - 9, "on_close": ga.o[:, 0] + 1, "on_n": 930})
    return ga, dfa, gb, dfb, on


def test_new_features_never_see_the_future():
    ga, _, gb, _, on = _pair()
    ga.attach_overnight(on).attach_other(gb)
    X, _ = F.compute(ga)
    t = 120
    gb2, ga2 = gb.subset(np.ones(len(gb), bool)), ga.subset(np.ones(len(ga), bool))
    rng = np.random.default_rng(5)
    for k in ("o", "h", "l", "c"):
        a = getattr(gb2, k).copy(); a[2, t + 1:] += rng.normal(0, 40, N_MIN - t - 1); setattr(gb2, k, a)
        b = getattr(ga2, k).copy(); b[2, t + 1:] += rng.normal(0, 40, N_MIN - t - 1); setattr(ga2, k, b)
    ga2.attach_overnight(on).attach_other(gb2)
    X2, _ = F.compute(ga2)
    new = [F.ALL_FEATURES.index(n) for g in ("overnight", "cross", "events") for n in F.GROUPS[g]]
    np.testing.assert_allclose(X[2, :t + 1][:, new], X2[2, :t + 1][:, new], atol=1e-5)
    # the overnight session must actually be used, and must not depend on today's RTH bars
    on_i = F.ALL_FEATURES.index("on_range_rel")
    assert X[2, 0, on_i] != 0 and X[2, 0, on_i] == X2[2, 0, on_i]


def test_live_features_match_research_with_new_data(tmp_path, monkeypatch):
    """The runner must build today's features (own bars, overnight session, the other index,
    the news calendar) exactly as research computes them for the same minute."""
    import datetime as dt
    import autobot.live as live
    from autobot.agent import Agent, Genome

    ga, dfa, gb, dfb, on = _pair(days=4, seed=31)
    day = str(ga.days[3])
    data = {"MES": dfa, "MNQ": dfb}
    monkeypatch.setattr(live, "LIVE_STATE", tmp_path / "s.json")
    monkeypatch.setattr(live, "LIVE_LOG", tmp_path / "l.jsonl")
    monkeypatch.setattr(live, "KILL_SWITCH", tmp_path / "STOP")
    monkeypatch.setattr(live, "load_real", lambda s: data[s][data[s]["day"] < day].assign(source="t"))
    monkeypatch.setattr(live, "load_overnight", lambda s, k: on[on["day"] < day])

    class Feed(live.Feed):
        name, realtime = "test", False
        minute = 0

        def today_bars(self, symbol):
            d = data[symbol]
            d = d[(d["day"] == day) & (d["minute"] < self.minute)]
            return d[["minute", "open", "high", "low", "close"]].reset_index(drop=True)

        def today_overnight(self, symbol):
            return on[on["day"] == day].iloc[0].to_dict() if symbol == "MES" else None

    feed = Feed()
    y, m, d = map(int, day.split("-"))
    r = live.Runner({"MES": Agent(Genome())}, feed, live.PaperBroker(), live.load_live_settings(),
                    clock=lambda: dt.datetime(y, m, d, 12, 0, tzinfo=live.TZ))
    ga.attach_overnight(on).attach_other(gb)
    X_research, _ = F.compute(ga)
    for minute in (5, 60, 200):
        feed.minute = minute + 1                     # bars 0..minute are complete
        for s in ("MES", "MNQ"):
            r.today[s] = feed.today_bars(s)
        x_live, _ = r._grid("MES", r.today["MES"])
        np.testing.assert_allclose(x_live[minute], X_research[3, minute], atol=1e-4,
                                   err_msg=f"minute {minute}")


def test_runner_reports_status_every_step(tmp_path, monkeypatch):
    """The Today panel must show what the bot is doing even before any trade."""
    import json as _json
    import autobot.live as live
    from autobot.agent import Agent, Genome
    monkeypatch.setattr(live, "LIVE_STATE", tmp_path / "s.json")
    monkeypatch.setattr(live, "LIVE_LOG", tmp_path / "l.jsonl")
    monkeypatch.setattr(live, "KILL_SWITCH", tmp_path / "STOP")
    monkeypatch.setattr(live, "load_real", lambda s: pd.DataFrame(columns=["day", "minute", "open", "high", "low", "close"]))

    class Empty(live.Feed):
        def today_bars(self, symbol):
            return pd.DataFrame(columns=["minute", "open", "high", "low", "close"])

    r = live.Runner({"MES": Agent(Genome())}, Empty(), live.PaperBroker(), live.load_live_settings())
    first = _json.loads((tmp_path / "s.json").read_text())
    assert first["watch"]["MES"]["status"] == "waiting for the first bar"
    r.step()
    st = _json.loads((tmp_path / "s.json").read_text())
    assert st["watch"]["MES"]["status"] == "no bars yet from the feed"
