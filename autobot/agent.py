"""One trading agent: a genome, the models it trains, and what it learned from its mistakes.

How an agent trades
-------------------
At the close of every candidate minute it predicts the result, in R (multiples of the
risk it would take), of a long and a short bracket trade. It takes the better side when
the prediction is in its top `select_pct`% of setups (calibrated on training data), it is inside its trading window, it is flat, and no
learned "mistake gate" blocks that context. The account layer (prop.py) then sizes the
trade and applies the daily stop and profit cap.

How it learns from its mistakes
-------------------------------
1. Out-of-fold replay: the training days are cut into blocks. Each block is predicted by
   a model that never saw it, and the agent trades those predictions. These are honest
   mistakes, not in-sample fits.
2. Hard-example weighting: the minutes where it took a trade and lost get extra weight
   (its `mistake_weight` gene) in the final fit, so the model learns what those losing
   setups looked like.
3. Mistake gates: losing trades are grouped by context (time of day, direction, trend,
   volatility, opening-range state). A context whose shrunk average result is clearly
   negative gets blocked. Each block is written up as a plain-English lesson.
4. Forward days: every new real futures day it trades on paper feeds back into 2 and 3
   at the next refit, weighted double because those are truly out of sample.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass, field

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import features as F
from .config import RESEARCH, RULES
from .prop import RiskPlan, pass_stats
from .sim import N_T, Outcomes

GROUP_NAMES = list(F.GROUPS)


# =============================================================================== genome
@dataclass
class Genome:
    symbol: str = "MES"
    model: str = "hgb"                    # hgb | ridge
    groups: list = field(default_factory=lambda: ["momentum", "meanrev", "time"])
    direction: str = "both"               # both | long | short
    stop_atr: float = 1.5
    rr: float = 1.5
    hold: int = 45
    select_pct: float = 5.0               # take only its top N% of candidate setups (calibrated on training)
    min_pred: float = -0.05               # ...and never a setup predicted below this many R
    start_min: int = 5                    # minutes after 9:30
    end_min: int = 240
    max_trades: int = 3
    cooldown: int = 5
    mistake_weight: float = 2.0
    gate_strength: float = 1.0            # 0 = no gates
    depth: int = 3
    lr: float = 0.06
    iters: int = 150
    contracts: int = 2
    risk_cap: float = 160.0
    daily_stop: float = 400.0
    daily_cap: float = 900.0

    def key(self) -> str:
        return hashlib.sha1(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:10]

    def risk(self) -> RiskPlan:
        return RiskPlan(self.contracts, self.risk_cap, self.daily_stop, self.daily_cap)

    def describe(self) -> str:
        side = {"both": "long+short", "long": "long only", "short": "short only"}[self.direction]
        t0 = _clock(self.start_min)
        t1 = _clock(self.end_min)
        return (f"{self.symbol} {side}, {self.model.upper()} on {'/'.join(self.groups)}; "
                f"stop {self.stop_atr:.1f} ATR, target {self.rr:.1f}R, max hold {self.hold}m; "
                f"takes its top {self.select_pct:.1f}% of setups {t0}-{t1} ET, up to {self.max_trades}/day, {self.contracts} micros, "
                f"daily stop ${self.daily_stop:.0f}, daily cap ${self.daily_cap:.0f}")


def _clock(m: int) -> str:
    t = 9 * 60 + 30 + m
    return f"{t // 60}:{t % 60:02d}"


SPACE = {
    "symbol": ["MES", "MNQ"],
    "model": ["hgb", "hgb", "ridge"],
    "direction": ["both", "both", "both", "long", "short"],
    "stop_atr": (0.6, 4.0), "rr": (0.7, 3.0), "hold": (8, 120), "select_pct": (0.5, 25.0), "min_pred": (-0.3, 0.3),
    "start_min": (0, 120), "end_min": (90, N_T - 1), "max_trades": (1, 6), "cooldown": (0, 30),
    "mistake_weight": (1.0, 4.0), "gate_strength": (0.0, 2.0), "depth": (2, 6),
    "lr": (0.02, 0.15), "iters": (60, 300), "contracts": (1, 6), "risk_cap": (60.0, 400.0),
    "daily_stop": (150.0, 900.0), "daily_cap": (400.0, 1200.0),
}


def random_genome(rng: random.Random) -> Genome:
    g = Genome()
    for k, v in SPACE.items():
        if isinstance(v, list):
            setattr(g, k, rng.choice(v))
        elif isinstance(v[0], int):
            setattr(g, k, rng.randint(*v))
        else:
            setattr(g, k, round(rng.uniform(*v), 3))
    g.groups = sorted(rng.sample(GROUP_NAMES, rng.randint(2, 5)))
    return _repair(g)


def mutate(g: Genome, rng: random.Random, rate: float = 0.3) -> Genome:
    d = asdict(g)
    for k, v in SPACE.items():
        if rng.random() > rate:
            continue
        if isinstance(v, list):
            d[k] = rng.choice(v)
        elif isinstance(v[0], int):
            span = max(1, (v[1] - v[0]) // 6)
            d[k] = int(min(max(d[k] + rng.randint(-span, span), v[0]), v[1]))
        else:
            d[k] = round(min(max(d[k] + rng.gauss(0, (v[1] - v[0]) / 8), v[0]), v[1]), 3)
    if rng.random() < rate:
        gs = set(d["groups"])
        gs ^= {rng.choice(GROUP_NAMES)}
        d["groups"] = sorted(gs) if len(gs) >= 2 else d["groups"]
    return _repair(Genome(**d))


def crossover(a: Genome, b: Genome, rng: random.Random) -> Genome:
    da, db = asdict(a), asdict(b)
    child = {k: (da[k] if rng.random() < 0.5 else db[k]) for k in da}
    return _repair(Genome(**child))


def _repair(g: Genome) -> Genome:
    if g.end_min < g.start_min + 30:
        g.end_min = min(N_T - 1, g.start_min + 30)
    g.groups = sorted(set(g.groups)) or ["momentum", "time"]
    return g


# =============================================================================== data views
@dataclass
class Segment:
    """Rows for one symbol over a set of days, everything an agent needs to trade them."""
    X: np.ndarray            # [days, N_T, F]
    out: Outcomes            # per-contract results for this agent's bracket
    days: np.ndarray

    def __len__(self):
        return len(self.days)


def build_segment(X_full: np.ndarray, out_full: Outcomes, day_idx: np.ndarray, days) -> Segment:
    sel = lambda a: a[day_idx]
    out = Outcomes(pnl={d: sel(out_full.pnl[d]) for d in (1, -1)}, risk=sel(out_full.risk),
                   exit_t={d: sel(out_full.exit_t[d]) for d in (1, -1)},
                   instant={d: sel(out_full.instant[d]) for d in (1, -1)})
    return Segment(X=X_full[day_idx, :N_T], out=out, days=np.asarray(days)[day_idx])


def concat_segments(a: Segment, b: Segment) -> Segment:
    cat = lambda x, y: np.concatenate([x, y])
    out = Outcomes(pnl={d: cat(a.out.pnl[d], b.out.pnl[d]) for d in (1, -1)},
                   risk=cat(a.out.risk, b.out.risk),
                   exit_t={d: cat(a.out.exit_t[d], b.out.exit_t[d]) for d in (1, -1)},
                   instant={d: cat(a.out.instant[d], b.out.instant[d]) for d in (1, -1)})
    return Segment(X=cat(a.X, b.X), out=out, days=cat(a.days, b.days))


# =============================================================================== contexts
CTX_I = {n: F.ALL_FEATURES.index(n) for n in ("tod", "day_ret", "atr_rel", "or_state",
                                               "ev_fomc", "ev_cpi", "ev_nfp")}


def context_keys(x: np.ndarray, t: int, d: int) -> list[str]:
    """Human-readable buckets a trade belongs to; mistake gates are learned over these."""
    side = "long" if d == 1 else "short"
    hour = ["9:30-10:30", "10:30-11:30", "11:30-13:00", "13:00-14:30", "14:30-15:30"][
        0 if t < 60 else 1 if t < 120 else 2 if t < 210 else 3 if t < 300 else 4]
    trend = "day up so far" if x[CTX_I["day_ret"]] > 0.05 else (
        "day down so far" if x[CTX_I["day_ret"]] < -0.05 else "day flat so far")
    vol = ("volatility rising" if x[CTX_I["atr_rel"]] > 1.15 else
           "volatility falling" if x[CTX_I["atr_rel"]] < 0.85 else "volatility normal")
    orb = {1.0: "above opening range", -1.0: "below opening range", 0.0: "inside opening range"}.get(
        float(np.round(x[CTX_I["or_state"]])), "inside opening range")
    keys = [f"{side} | {hour}", f"{side} | {trend}", f"{side} | {vol}", f"{side} | {orb}"]
    for name, label in (("ev_fomc", "on Fed decision days"), ("ev_cpi", "on CPI days"),
                        ("ev_nfp", "on jobs-report days")):
        if x[CTX_I[name]] > 0.5:
            keys.append(f"{side} | {label}")
    return keys


# =============================================================================== agent
@dataclass
class Trade:
    day: str
    t: int
    d: int
    pnl: float           # per contract, net
    risk: float          # per contract
    pred: float
    instant: bool
    ctx: list

    @property
    def r(self) -> float:
        return self.pnl / self.risk


class Agent:
    def __init__(self, genome: Genome, agent_id: str | None = None):
        self.g = genome
        self.id = agent_id or genome.key()
        self.models = {}
        self.cols = F.columns(genome.groups)
        self.gates: dict[str, dict] = {}
        self.lessons: list[dict] = []
        self.forward_trades: list[Trade] = []
        self.oof_trades: list[Trade] = []
        self.thr: float = 9.0                 # set by learn()

    # ------------------------------------------------------------------ rows
    def _rows(self, seg: Segment, mistakes: set | None = None, w_extra: float = 1.0):
        g = self.g
        ts = np.arange(g.start_min, g.end_min + 1, RESEARCH.candidate_every)
        X = seg.X[:, ts][..., self.cols].reshape(-1, len(self.cols))
        ys = {}
        for d in (1, -1):
            r = seg.out.pnl[d][:, ts] / seg.out.risk[:, ts]
            ys[d] = np.clip(r, -1.5, g.rr + 0.3).reshape(-1)
        D = len(seg)
        w = np.repeat(np.linspace(0.6, 1.4, D), len(ts)) * w_extra  # recent days count more
        if mistakes:
            key = np.array([f"{seg.days[i]}|{t}" for i in range(D) for t in ts])
            hit = np.isin(key, list(mistakes))
            w = np.where(hit, w * g.mistake_weight, w)
        return X, ys, w

    def _new_model(self):
        g = self.g
        if g.model == "ridge":
            return make_pipeline(StandardScaler(), Ridge(alpha=50.0))
        return HistGradientBoostingRegressor(max_depth=g.depth, learning_rate=g.lr,
                                             max_iter=g.iters, l2_regularization=1.0,
                                             min_samples_leaf=200, random_state=0)

    def _fit(self, X, ys, w) -> dict:
        models = {}
        for d in (1, -1):
            if (self.g.direction == "long" and d == -1) or (self.g.direction == "short" and d == 1):
                continue
            m = self._new_model()
            if isinstance(m, HistGradientBoostingRegressor):
                m.fit(X, ys[d], sample_weight=w)
            else:
                m.fit(X, ys[d], ridge__sample_weight=w)
            models[d] = m
        return models

    def predict(self, seg: Segment, models: dict | None = None) -> dict:
        models = models or self.models
        Xs = seg.X[..., self.cols].reshape(-1, len(self.cols))
        out = {}
        for d in (1, -1):
            out[d] = (models[d].predict(Xs).reshape(len(seg), N_T) if d in models
                      else np.full((len(seg), N_T), -9.0))
        return out

    # ------------------------------------------------------------------ trading
    def trade(self, seg: Segment, preds: dict, use_gates: bool = True) -> list[list[Trade]]:
        g = self.g
        thr = self.thr
        best_d = np.where(preds[1] >= preds[-1], 1, -1)
        best_p = np.maximum(preds[1], preds[-1])
        days_out = []
        for i in range(len(seg)):
            cand = np.nonzero(best_p[i, g.start_min:g.end_min + 1] > thr)[0] + g.start_min
            trades, free_at = [], -1
            for t in cand:
                if t < free_at or len(trades) >= g.max_trades:
                    continue
                if (t - g.start_min) % RESEARCH.candidate_every:
                    continue
                d = int(best_d[i, t])
                ctx = context_keys(seg.X[i, t], int(t), d)
                if use_gates and any(c in self.gates for c in ctx):
                    continue
                trades.append(Trade(str(seg.days[i]), int(t), d, float(seg.out.pnl[d][i, t]),
                                    float(seg.out.risk[i, t]), float(best_p[i, t]),
                                    bool(seg.out.instant[d][i, t]), ctx))
                free_at = int(seg.out.exit_t[d][i, t]) + 1 + g.cooldown
            days_out.append(trades)
        return days_out

    def random_twin(self, seg: Segment, days_trades: list[list[Trade]], seed: int = 3) -> list[list[Trade]]:
        """Same days, same number of trades per day, random timing and direction.
        Whatever the agent does better than this is skill rather than risk shaping."""
        rng = np.random.default_rng(seed)
        g = self.g
        out = []
        for i, real in enumerate(days_trades):
            k = len(real)
            trades, free_at = [], -1
            ts = np.sort(rng.integers(g.start_min, g.end_min + 1, size=4 * k + 4))
            for t in ts:
                if len(trades) >= k:
                    break
                if t < free_at:
                    continue
                d = int(rng.choice([1, -1])) if g.direction == "both" else (1 if g.direction == "long" else -1)
                trades.append(Trade(str(seg.days[i]), int(t), d, float(seg.out.pnl[d][i, t]),
                                    float(seg.out.risk[i, t]), 0.0, bool(seg.out.instant[d][i, t]), []))
                free_at = int(seg.out.exit_t[d][i, t]) + 1 + g.cooldown
            out.append(trades)
        return out

    # ------------------------------------------------------------------ learning
    def learn(self, train: Segment, n_folds: int = 3, extra_forward: list[Trade] | None = None) -> None:
        """Out-of-fold replay -> mistakes -> weighted final fit -> gates and lessons."""
        D = len(train)
        folds = np.array_split(np.arange(D), n_folds)
        oof = []
        for k, idx in enumerate(folds):
            mask = np.ones(D, bool)
            mask[idx] = False
            sub = _subset(train, mask)
            X, ys, w = self._rows(sub)
            models = self._fit(X, ys, w)
            held = _subset(train, ~mask)
            preds = self.predict(held, models)
            self.thr = self._calibrate(sub, models)
            for day in self.trade(held, preds, use_gates=False):
                oof.extend(day)
        self.oof_trades = oof
        fwd = extra_forward or []
        mistakes = {f"{t.day}|{t.t}" for t in oof + fwd if t.pnl < 0}
        X, ys, w = self._rows(train, mistakes)
        self.models = self._fit(X, ys, w)
        self.thr = self._calibrate(train)
        self._learn_gates(oof, fwd)

    def _calibrate(self, seg: Segment, models: dict | None = None) -> float:
        """Entry bar = the agent's top select_pct% of training setups, never below min_pred."""
        g = self.g
        p = self.predict(seg, models)
        best = np.maximum(p[1], p[-1])[:, g.start_min:g.end_min + 1:RESEARCH.candidate_every]
        q = float(np.quantile(best, 1 - g.select_pct / 100.0)) if best.size else 9.0
        return max(q, g.min_pred)

    def _learn_gates(self, oof: list[Trade], fwd: list[Trade]) -> None:
        self.gates, self.lessons = {}, []
        if self.g.gate_strength <= 0.05:
            return
        stats: dict[str, list] = {}
        for t in oof:
            for c in t.ctx:
                stats.setdefault(c, []).append((t.r, 1.0))
        for t in fwd:  # forward mistakes are truly out of sample: count them double
            for c in t.ctx:
                stats.setdefault(c, []).append((t.r, 2.0))
        cut = -0.12 / self.g.gate_strength
        for c, v in stats.items():
            r = np.array([a for a, _ in v])
            w = np.array([b for _, b in v])
            n = w.sum()
            shrunk = float((r * w).sum() / (n + 20.0))   # pulls small samples toward zero
            if n >= 15 and shrunk < cut:
                self.gates[c] = {"n": int(len(r)), "avg_r": round(float(r.mean()), 3),
                                 "win_rate": round(float((r > 0).mean()), 3),
                                 "shrunk_r": round(shrunk, 3)}
        for c, s in sorted(self.gates.items(), key=lambda kv: kv[1]["shrunk_r"]):
            side, ctx = c.split(" | ")
            self.lessons.append({
                "rule": f"Stop taking {side} trades when {ctx}",
                "evidence": f"{s['n']} past trades there won {s['win_rate']:.0%} and averaged "
                            f"{s['avg_r']:+.2f}R",
                **s})

    def importances(self, seg: Segment) -> list[tuple[str, float]]:
        """Which inputs move its predictions most (correlation with the prediction)."""
        names = [F.ALL_FEATURES[i] for i in self.cols]
        Xs = seg.X[:, self.g.start_min:self.g.end_min + 1][..., self.cols].reshape(-1, len(self.cols))
        if len(Xs) > 40000:
            Xs = Xs[np.random.default_rng(0).choice(len(Xs), 40000, replace=False)]
        p = sum(m.predict(Xs) for m in self.models.values())
        out = []
        for j, n in enumerate(names):
            s = Xs[:, j].std()
            c = float(np.corrcoef(Xs[:, j], p)[0, 1]) if s > 0 and p.std() > 0 else 0.0
            out.append((n, round(abs(c) if not math.isnan(c) else 0.0, 3)))
        return sorted(out, key=lambda kv: -kv[1])[:8]


def _subset(seg: Segment, mask: np.ndarray) -> Segment:
    out = Outcomes(pnl={d: seg.out.pnl[d][mask] for d in (1, -1)}, risk=seg.out.risk[mask],
                   exit_t={d: seg.out.exit_t[d][mask] for d in (1, -1)},
                   instant={d: seg.out.instant[d][mask] for d in (1, -1)})
    return Segment(X=seg.X[mask], out=out, days=seg.days[mask])


# =============================================================================== scoring
def day_arrays(days_trades: list[list[Trade]]) -> list[tuple[np.ndarray, np.ndarray]]:
    return [(np.array([t.pnl for t in d]), np.array([t.risk for t in d])) for d in days_trades]


def trade_stats(days_trades: list[list[Trade]]) -> dict:
    ts = [t for d in days_trades for t in d]
    n = len(ts)
    if n < 2:
        return {"trades": n, "per_trade": 0.0, "avg_r": 0.0, "win_rate": 0.0, "t_stat": 0.0,
                "p_value": 1.0, "trades_per_day": n / max(len(days_trades), 1),
                "microscalp_share": 0.0, "total_usd_1lot": 0.0}
    pnl = np.array([t.pnl for t in ts])
    r = np.array([t.r for t in ts])
    se = pnl.std(ddof=1) / math.sqrt(n)
    tstat = pnl.mean() / se if se > 0 else 0.0
    p = 0.5 * math.erfc(tstat / math.sqrt(2))  # one-sided: expectancy > 0
    return {"trades": n, "per_trade": round(float(pnl.mean()), 2), "avg_r": round(float(r.mean()), 3),
            "win_rate": round(float((pnl > 0).mean()), 3), "t_stat": round(float(tstat), 2),
            "p_value": round(float(p), 4), "trades_per_day": round(n / len(days_trades), 2),
            "microscalp_share": round(float(np.mean([t.instant for t in ts])), 3),
            "total_usd_1lot": round(float(pnl.sum()), 2)}


def score(agent: Agent, seg: Segment, n_paths: int = 300) -> dict:
    preds = agent.predict(seg)
    days = agent.trade(seg, preds)
    twin = agent.random_twin(seg, days)
    risk = agent.g.risk()
    mine = pass_stats(day_arrays(days), risk, n_paths)
    rand = pass_stats(day_arrays(twin), risk, n_paths)
    return {
        "days": len(seg),
        "from": str(seg.days[0]) if len(seg) else None,
        "to": str(seg.days[-1]) if len(seg) else None,
        "stats": trade_stats(days),
        "random_stats": trade_stats(twin),
        "prop": mine,
        "random_prop": rand,
        "edge_pp": round(100 * (mine["pass_rate"] - rand["pass_rate"]), 1),
        "daily_pnl_1lot": [round(sum(t.pnl for t in d), 2) for d in days],
        "_days": days,
        "_twin": twin,
    }


def combine(days, twin, risk, n_paths: int = 300) -> dict:
    """One evaluation over several walk-forward blocks' trades, in time order."""
    mine = pass_stats(day_arrays(days), risk, n_paths)
    rand = pass_stats(day_arrays(twin), risk, n_paths)
    return {"days": len(days), "stats": trade_stats(days), "random_stats": trade_stats(twin),
            "prop": mine, "random_prop": rand,
            "edge_pp": round(100 * (mine["pass_rate"] - rand["pass_rate"]), 1),
            "daily_pnl_1lot": [round(sum(t.pnl for t in d), 2) for d in days]}


EVIDENCE_TRADES = 80     # a block's score counts half at 80 trades, ~80% at 300


def _fit_one(v: dict) -> float:
    ev = v["prop"]["ev_per_attempt"]
    ev_r = v["random_prop"]["ev_per_attempt"]
    prog = v["prop"]["progress"] - v["random_prop"]["progress"]
    raw = ev + (ev - ev_r) + 150.0 * prog + 50.0 * v["prop"]["progress"]
    # Shrink toward the do-nothing score (an attempt that times out: two months of fees)
    # in proportion to how little evidence the block has. A great result on 40 trades is
    # mostly luck; the same result on 300 trades is worth far more.
    base = -2 * RULES.eval_fee
    n = v["stats"]["trades"]
    return base + (raw - base) * n / (n + EVIDENCE_TRADES)


def fitness(valid: dict) -> float:
    """Expected $ per eval attempt, plus how much of it beats random entries, plus a small
    smooth term for progress toward the target (mostly beyond random).

    Scored on each walk-forward validation block (each traded by a model that never saw it)
    and the WORST block counts, so an agent that only shines in one stretch of market cannot
    win. Agents with too few trades to judge are ranked last."""
    folds = valid.get("folds") or [valid]
    n_min = min(f["stats"]["trades"] for f in folds)
    if valid["stats"]["trades"] < 60 or n_min < 15:
        return -1e6 + valid["stats"]["trades"]
    return round(min(_fit_one(f) for f in folds), 2)
