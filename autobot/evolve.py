"""Population-based search: many agents in parallel, the fittest breed, the rest are replaced.

Data split, per symbol, in time order (walk-forward):
    fold k  the agent is trained on all days before validation block k (40-53%, 53-66%,
            66-80% of history) and trades that block; fitness is its WORST block
    holdout (last 20%) reported for every agent, never used to choose one

Fitness = expected $ per Tradeify attempt + how much of that beats a random-entry twin
(same days, same number of trades, random timing and direction). The second term keeps
evolution from rewarding pure risk shaping: lottery-like configs pass sometimes even
with no edge, but so does their random twin.
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import os
import pickle
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from functools import lru_cache

import numpy as np

from . import features as F
from .agent import Agent, Genome, build_segment, combine, crossover, fitness, mutate, random_genome, score
from .config import RESEARCH, STATE
from .data import data_version, research_grids
from .sim import bracket_outcomes

_SPAWN = multiprocessing.get_context("spawn")   # never fork: threads + fork can deadlock on Linux
log = logging.getLogger("autobot.evolve")

POP_FILE = STATE / "population.json"
META_FILE = STATE / "research_meta.json"
HIST_FILE = STATE / "history.json"
REPORTS_FILE = STATE / "reports.json"
HOF_FILE = STATE / "hall_of_fame.json"

# ------------------------------------------------------------------------- worker side
_W: dict = {}


def _init_worker(fold_epoch: int = 0):
    import warnings
    warnings.filterwarnings("ignore")
    walk = walk_cuts(fold_epoch)
    grids = research_grids()
    _W["grids"] = grids
    _W["X"], _W["atr"], _W["splits"] = {}, {}, {}
    for s, g in grids.items():
        X, atr = F.compute(g)
        _W["X"][s], _W["atr"][s] = X, atr
        n = len(g) - 1                       # day 0 is feature warm-up
        cut = [1 + int(n * f) for f in walk]
        _W["splits"][s] = {"folds": [(np.arange(1, cut[k]), np.arange(cut[k], cut[k + 1]))
                                     for k in range(len(cut) - 1)],
                           "holdout": np.arange(cut[-1], len(g))}


# Walk-forward boundaries as fractions of history: three validation blocks, each predicted
# by a model trained only on the days before it; the last 20% is the untouched holdout.
WALK = (0.40, 0.53, 0.66, 0.80)
# Heavy search on FIXED validation blocks learns their noise (seen live: 90% pass rates in
# all three blocks, 1% on the holdout). So the inner boundaries move every ROTATE_EVERY
# generations and the survivors are re-scored on the new blocks. The holdout start (80%)
# never moves.
ROTATE_EVERY = 25
FIT_VERSION = 2          # bump whenever the fitness definition changes; forces a re-score
FEATURE_VERSION = 2      # bump when new feature groups appear; seeds agents that use them
NEW_GROUPS = ("overnight", "cross", "events")


def new_feature_immigrants(rng: random.Random, n: int = 16) -> list[dict]:
    """Agents built around the newest information, so evolution actually tries it instead
    of waiting for mutation to stumble on it."""
    out = []
    for i in range(n):
        g = random_genome(rng)
        extra = [NEW_GROUPS[i % len(NEW_GROUPS)]]
        if i % 2:
            extra.append(rng.choice(NEW_GROUPS))
        base = [x for x in g.groups if x not in NEW_GROUPS][:3] or ["momentum", "time"]
        g.groups = sorted(set(base + extra))
        if i < 4:
            g.symbol = "MES" if i % 2 else "MNQ"
        out.append(asdict(g))
    return out


def walk_cuts(fold_epoch: int) -> tuple:
    if fold_epoch <= 0:
        return WALK
    r = random.Random(1000 + fold_epoch)
    inner = sorted(min(0.74, max(0.30, w + r.uniform(-0.05, 0.05))) for w in WALK[:3])
    inner = [inner[0], max(inner[1], inner[0] + 0.08), 0.0]
    inner[2] = max(min(0.74, WALK[2] + r.uniform(-0.05, 0.05)), inner[1] + 0.08)
    return (round(inner[0], 3), round(inner[1], 3), round(min(inner[2], 0.74), 3), WALK[3])


def behavior_sig(r: dict) -> tuple:
    """Agents with identical validation behaviour are clones, whatever their genes say."""
    v = r["valid"]["stats"]
    return (r["genome"]["symbol"], v["trades"], round(v["per_trade"], 1))


@lru_cache(maxsize=6)
def _outcomes(symbol: str, stop_atr: float, rr: float, hold: int):
    return bracket_outcomes(_W["grids"][symbol], _W["atr"][symbol], stop_atr, rr, hold)


def evaluate(genome_dict: dict) -> dict:
    t0 = time.time()
    g = Genome(**genome_dict)
    if not _W:
        _init_worker()
    s = g.symbol
    out = _outcomes(s, g.stop_atr, g.rr, g.hold)
    days = _W["grids"][s].days
    X = _W["X"][s]
    folds, all_days, all_twin, agent, va = [], [], [], None, None
    for tr_idx, va_idx in _W["splits"][s]["folds"]:
        agent = Agent(g)
        agent.learn(build_segment(X, out, tr_idx, days))
        va = build_segment(X, out, va_idx, days)
        r = score(agent, va, n_paths=150)
        folds.append({"from": r["from"], "to": r["to"], "stats": r["stats"],
                      "prop": r["prop"], "random_prop": r["random_prop"], "edge_pp": r["edge_pp"]})
        all_days += r["_days"]
        all_twin += r["_twin"]
    v = combine(all_days, all_twin, g.risk())
    v["folds"] = folds
    v["from"], v["to"] = folds[0]["from"], folds[-1]["to"]
    # the holdout is traded by the last walk-forward model (trained on everything before it
    # except the final validation block) and is never used for selection
    h = score(agent, build_segment(X, out, _W["splits"][s]["holdout"], days))
    rep = {
        "id": agent.id,
        "genome": asdict(g),
        "describe": g.describe(),
        "valid": v,
        "holdout": {k: h[k] for k in h if not k.startswith("_")},
        "fitness": fitness(v),
        "lessons": agent.lessons,
        "n_gates": len(agent.gates),
        "oof_trades": len(agent.oof_trades),
        "importances": agent.importances(va),
        "seconds": round(time.time() - t0, 1),
    }
    agent.oof_trades = []
    with open(STATE / "agents" / f"{agent.id}.pkl", "wb") as fh:
        pickle.dump(agent, fh)
    return rep


# ------------------------------------------------------------------------- state io
def _load(path, default):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    os.replace(tmp, path)


def load_reports() -> dict:
    return _load(REPORTS_FILE, {})


# ------------------------------------------------------------------------- generation
def seed_population(rng: random.Random) -> list[dict]:
    """Random agents, plus hand-built seeds covering the classic intraday ideas."""
    seeds = [
        Genome(symbol="MES", groups=["momentum", "orb", "time"], stop_atr=1.5, rr=2.0, hold=60,
               start_min=15, end_min=150),                                  # opening-range momentum
        Genome(symbol="MNQ", groups=["momentum", "orb", "time"], stop_atr=1.5, rr=2.0, hold=60,
               start_min=15, end_min=150),
        Genome(symbol="MES", groups=["meanrev", "levels", "vol"], stop_atr=2.0, rr=1.0, hold=30),  # fade
        Genome(symbol="MNQ", groups=["meanrev", "levels", "vol"], stop_atr=2.0, rr=1.0, hold=30),
        Genome(symbol="MES", model="ridge", groups=["momentum", "meanrev", "levels", "time"]),
        Genome(symbol="MNQ", model="ridge", groups=["momentum", "meanrev", "levels", "time"]),
    ]
    pop = [asdict(s) for s in seeds]
    while len(pop) < RESEARCH.population:
        pop.append(asdict(random_genome(rng)))
    return pop


def next_population(ranked: list[dict], rng: random.Random) -> list[dict]:
    elite, sigs = [], set()
    for r in ranked:                      # best agents, one per distinct behaviour
        if behavior_sig(r) in sigs:
            continue
        sigs.add(behavior_sig(r))
        elite.append(Genome(**r["genome"]))
        if len(elite) >= RESEARCH.survivors:
            break
    pop = [asdict(g) for g in elite]
    seen = {g.key() for g in elite}
    while len(pop) < RESEARCH.population:
        roll = rng.random()
        if roll < 0.6:
            child = mutate(rng.choice(elite), rng)
        elif roll < 0.85:
            child = mutate(crossover(rng.choice(elite), rng.choice(elite), rng), rng, 0.1)
        else:
            child = random_genome(rng)                 # fresh blood against premature convergence
        if child.key() not in seen:
            seen.add(child.key())
            pop.append(asdict(child))
    return pop


def run_generation(workers: int | None = None, deadline: float | None = None) -> dict | None:
    """Evaluate the current population, record it, breed the next one."""
    hist = _load(HIST_FILE, [])
    gen = len(hist)
    rng = random.Random(RESEARCH.seed + gen)
    pop = _load(POP_FILE, None) or seed_population(rng)
    reports = load_reports()
    seen = _load(SEEN_FILE, {})
    meta = _load(META_FILE, {})
    fold_epoch = gen // ROTATE_EVERY
    ver = f"{data_version()}|fit{FIT_VERSION}|folds{fold_epoch}"
    if meta.get("data_version") not in (None, ver):
        # The history grew, the fitness changed, or the validation blocks rotated: old scores
        # are not comparable. Archive them and re-score the population and the squad.
        from .forward import squad_ids
        log.info("research scoring changed (%s -> %s); re-scoring", meta.get("data_version"), ver)
        (STATE / f"reports_until_gen{gen}.json").write_text(json.dumps(reports))
        for old in sorted(STATE.glob("reports_until_gen*.json"),
                          key=lambda p: p.stat().st_mtime)[:-3]:
            old.unlink(missing_ok=True)      # keep the last three archives
        squad_genomes = [reports[i]["genome"] for i in squad_ids() if i in reports]
        reports, seen = {}, {}
        _save(REPORTS_FILE, reports)
        _save(SEEN_FILE, seen)
        keys = {Genome(**g).key() for g in pop}
        pop = pop + [g for g in squad_genomes if Genome(**g).key() not in keys]
    # a score whose model file is gone (e.g. lost to an interrupted write) is useless:
    # drop it so nothing (leaderboard, squad) can point at a missing model
    orphans = [k for k in reports if not (STATE / "agents" / f"{k}.pkl").exists()]
    if orphans:
        log.warning("dropping %d scores without model files: %s", len(orphans), orphans[:5])
        for k in orphans:
            reports.pop(k)
        _save(REPORTS_FILE, reports)
    meta["data_version"] = ver
    if meta.get("features") != FEATURE_VERSION:
        keys = {Genome(**g).key() for g in pop}
        fresh = [g for g in new_feature_immigrants(rng) if Genome(**g).key() not in keys]
        log.info("new feature groups %s: seeding %d agents that use them", NEW_GROUPS, len(fresh))
        pop = pop + fresh
        meta["features"] = FEATURE_VERSION
    _save(META_FILE, meta)
    todo = [g for g in pop if Genome(**g).key() not in reports and Genome(**g).key() not in seen]
    workers = workers or RESEARCH.workers
    log.info("generation %d: %d agents, %d new", gen, len(pop), len(todo))
    if todo:
        with ProcessPoolExecutor(min(workers, len(todo)), initializer=_init_worker,
                                 initargs=(fold_epoch,), mp_context=_SPAWN) as ex:
            futs = [ex.submit(evaluate, g) for g in todo]
            for f in as_completed(futs):
                try:
                    rep = f.result()
                except Exception as exc:  # a broken genome must not stop the search
                    log.exception("agent failed: %s", exc)
                    continue
                rep["born"] = gen
                reports[rep["id"]] = rep
                if deadline and time.time() > deadline:
                    log.info("deadline reached mid-generation")
        _save(REPORTS_FILE, reports)
    ranked = sorted((reports[Genome(**g).key()] for g in pop if Genome(**g).key() in reports),
                    key=lambda r: -r["fitness"])
    if not ranked:
        return None
    fits = [r["fitness"] for r in ranked if r["fitness"] > -1e5]
    best = ranked[0]
    entry = {
        "gen": gen,
        "time": time.strftime("%Y-%m-%d %H:%M"),
        "evaluated_total": len(reports) + len(seen),
        "best_id": best["id"],
        "best_fitness": best["fitness"],
        "median_fitness": float(np.median(fits)) if fits else None,
        "best_valid_pass": best["valid"]["prop"]["pass_rate"],
        "best_valid_random_pass": best["valid"]["random_prop"]["pass_rate"],
        "best_holdout_pass": best["holdout"]["prop"]["pass_rate"],
        "best_holdout_random_pass": best["holdout"]["random_prop"]["pass_rate"],
        "best_holdout_ev": best["holdout"]["prop"]["ev_per_attempt"],
        "best_holdout_p": best["holdout"]["stats"]["p_value"],
        "median_valid_pass": float(np.median([r["valid"]["prop"]["pass_rate"] for r in ranked])),
        "median_valid_edge_pp": float(np.median([r["valid"]["edge_pp"] for r in ranked])),
    }
    hist.append(entry)
    _save(HIST_FILE, hist)
    _update_hof(reports)
    _prune(reports, pop)
    _save(POP_FILE, next_population(ranked, rng))
    return entry


KEEP = 300
SEEN_FILE = STATE / "seen.json"


def _prune(reports: dict, pop: list[dict]) -> None:
    """Keep full reports and models for the best KEEP agents, the live population and every
    agent with a forward-test ledger; everything else is reduced to a one-line summary so
    disk use stays flat no matter how long research runs."""
    keep = {r["id"] for r in sorted(reports.values(), key=lambda r: -r["fitness"])[:KEEP]}
    keep |= {Genome(**g).key() for g in pop}
    keep |= {p.stem for p in (STATE / "forward").glob("*.pkl") if "." not in p.stem}
    try:                                           # squad members, traded or not yet
        keep |= set(json.loads((STATE / "squad.json").read_text())["members"])
    except Exception:
        pass
    drop = [k for k in reports if k not in keep]
    if not drop:
        return
    seen = _load(SEEN_FILE, {})
    for k in drop:
        r = reports.pop(k)
        seen[k] = {"fitness": r["fitness"], "genome": r["genome"],
                   "holdout_pass": r["holdout"]["prop"]["pass_rate"],
                   "holdout_random_pass": r["holdout"]["random_prop"]["pass_rate"]}
        (STATE / "agents" / f"{k}.pkl").unlink(missing_ok=True)
    _save(SEEN_FILE, seen)
    _save(REPORTS_FILE, reports)


def evaluated_count() -> int:
    return len(load_reports()) + len(_load(SEEN_FILE, {}))


def _update_hof(reports: dict) -> None:
    ranked = sorted(reports.values(), key=lambda r: -r["fitness"])[:20]
    _save(HOF_FILE, [r["id"] for r in ranked])


def hall_of_fame(n: int = 20) -> list[dict]:
    reports = load_reports()
    return [reports[i] for i in _load(HOF_FILE, []) if i in reports][:n]


def load_agent(agent_id: str) -> Agent:
    with open(STATE / "agents" / f"{agent_id}.pkl", "rb") as fh:
        return pickle.load(fh)


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=1)
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    for _ in range(a.generations):
        e = run_generation(a.workers)
        print(json.dumps(e, indent=1))
