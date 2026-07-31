# DayTrading AI — System Design (v1)

> Written with Jay, 2026-07-26. This is the blueprint we build against. It supersedes the
> ad-hoc approach described in README §2. Goal: an autonomous, drawdown-aware RL agent that
> can pass and hold a **Tradeify Select $50K** account, trading MES/MNQ micros, deciding at
> **tick resolution** (no hindsight), flat by 4:59 PM ET.

---

## 1. Success criteria (what "working and correct" means)

1. **Passes the Tradeify Select 50K eval in simulation**: reaches +$3,000 without touching the
   $2,000 EOD trailing drawdown, respecting the 40% consistency rule and ≥3 trading days.
2. **No lookahead bias**: every decision uses only information available at that tick.
3. **Train/serve parity**: the agent trades live the exact way it was trained (same features,
   same fill model, same rules).
4. **Positive expectancy out-of-sample** on a walk-forward split it never trained on.
5. **Cheap**: target end-to-end data + infra cost ≈ $0–$30 (see §6).

---

## 2. Architecture

```
 HISTORICAL (bootstrap)          TRAINING                         LIVE
 ┌──────────────────┐   ┌───────────────────────────┐   ┌────────────────────┐
 │ Databento         │   │  Tick-Replay Gym Env       │   │ Tradovate API      │
 │ MES/MNQ tick/1s   ├──►│  (enforces Tradeify rules) │   │ real-time ticks +  │
 │ (one-time pull)   │   │            │               │   │ order execution    │
 └──────────────────┘   │   supervised signal        │   └─────────┬──────────┘
 ┌──────────────────┐   │   proposers (S1/S2/S3)     │             │
 │ Self-recorded     ├──►│            │               │◄── same policy ──┐      │
 │ live ticks (free, │   │   RL risk-manager (PPO)    │   deployed here  │      │
 │ grows over time)  │   │   → take/skip, size, exit  │                  │      │
 └──────────────────┘   └───────────────────────────┘   ┌──────────────┴────┐ │
                                                          │ Live runner       │ │
                                                          │ (loads trained    ├─┘
                                                          │  policy, paper 1st)│
                                                          └───────────────────┘
```

Two-layer model (deliberately **not** end-to-end deep RL — too unstable/overfit on financial data):

- **Signal proposers** (keep + fix the existing XGBoost strategies 1/2/3): answer *"is a setup
  forming, which direction, at what level?"* Retrained without lookahead.
- **RL risk-manager** (new, the core of this project): given a proposed setup + full account
  state, decide **take or skip**, **size (# micros)**, and **when to exit**. This is the layer
  that actually determines whether we pass the eval, and it's small/stable enough to train well.

---

## 3. Data pipeline

| Layer | Source | Schema | Cost | Notes |
|---|---|---|---|---|
| Historical bootstrap | **Dukascopy** free feed | tick (bid/ask) → aggregate to 1s | **$0, no account, no card** | `USA500` (S&P/ES proxy) + `USATEC` (Nasdaq/NQ proxy), back to 2012. Pulled directly by us. |
| Live real-time | **Tradovate API** | trades/quotes | $0 (incl. w/ account) | Also the execution venue. Real MES/MNQ. |
| Self-recorded | Tradovate/TV live feed → local parquet | tick | $0 | Grows a proprietary dataset from the exact feed we trade. |

- **Proxy caveat:** Dukascopy `USA500`/`USATEC` are index CFDs, not the MES/MNQ contract. The
  *intrabar movement* (real tick-level wick/bounce dynamics) is what we train on — it tracks
  ES/NQ closely in shape. Absolute prices, tick size, and contract specs are applied via the
  Tradeify rules layer, and final calibration + live trading use the real Tradovate feed.
  Standard "train on abundant proxy → validate/fine-tune on target instrument" approach.
- Databento was considered but its $125 credit **requires a credit card** — rejected. Dukascopy
  needs neither. (Validated 2026-07-26: pulled 5,828 real S&P ticks in one hour, no auth.)
- yfinance is **retired** for training (delayed, gappy, continuous-proxy). May stay as a
  free sanity cross-check only.
- Storage: local parquet in `data/ticks/`. Tick data is large but two micros for a couple
  years compresses to a few GB — fine locally.

### Fill model (critical for correctness)
Because we have the tick path, entries/exits are filled **only if price actually traded there**:
- Market order → fill at next traded tick + modeled slippage (1 tick default).
- Limit/level entry → fill only if a tick trades at/through the level.
- SL/TP → triggered by the first tick that crosses them, in tick order (no "which came first
  in the bar" guessing). This removes the current system's biggest simulation lie.

---

## 4. The environment (tick-replay, Tradeify-accurate)

A `gymnasium` env in `src/prop_env.py`. One **episode = one trading day** (open → forced flat
by 4:59 PM ET). An eval attempt = a sequence of daily episodes sharing one account balance.

### Hard rules enforced by the env (from confirmed Tradeify Select 50K)
- EOD trailing drawdown **$2,000**, trails peak *closing* NetLiq; **locks at $50,100** once EOD
  balance ≥ $52,100. Touch the floor at EOD → **episode death** (account blown).
- Profit target **$3,000** (balance ≥ $53,000 → pass).
- **40% consistency**: no single day > 40% of cumulative profit (eval only).
- Max **40 micros** (we'll cap far lower — see risk budget).
- Min **3 trading days**.
- **Flat by 4:59 PM ET** (12:59 PM ET holidays) — no overnight holds.
- Daily loss limit: **none** on standard Select / **$1,000** on "Select Daily" → 🟡 config flag,
  Jay to confirm which he has.

### Risk budget the agent trains under (balanced stance)
| Param | Value |
|---|---|
| Max risk / trade | ~$150 (≈7.5% of DD) |
| Self-imposed daily stop | ~$400 |
| Daily profit ceiling (consistency) | ~$1,000 |
| Default size | 1 micro; scale to 2–3 only when buffer-to-floor large AND signal strong |
| Setup filter | skip if structural stop risk > budget (kills the $535 MNQ stops) |

### State (observation) — past-only, per decision tick
- **Market (from ticks so far):** recent price path window, forming-bar running O/H/L, time
  elapsed in bar, rolling volatility, distance to the watched level, "did price just wick
  through and start recovering" flags.
- **Signal:** proposer direction + probability (S1/S2/S3), which strategy fired.
- **Account:** $ to drawdown floor, $ to target, today's realized PnL, day index, open
  position + unrealized PnL, contracts in use, minutes to 4:59 PM ET flat.

### Actions
Discrete: `{skip, enter_long, enter_short}` × size `{1,2,3}`, plus `{hold, exit_now}` while in
a position. (Start simple; can expand exit logic later.)

### Reward (per episode, shaped for the eval — not raw PnL)
- **+R_pass** when balance ≥ $53,000 (large).
- **−R_blown** when EOD balance ≤ trailing floor (dominant negative — this is the lesson).
- Step: realized PnL (scaled to $) − per-trade cost (commissions+slippage) − proximity-to-floor
  penalty (rises as buffer shrinks) − consistency penalty (if a day > 40% of cumulative profit)
  − small time penalty (discourage never trading).

To decide only where it matters (tractability): the agent is *queried* mainly when a proposer
signals or price nears a watched level, not on every one of millions of idle ticks.

---

## 5. RL approach (staged, cheap, stable)

1. **Stage 0 — supervised fix:** rebuild S1/S2/S3 features with **no lookahead**, label via the
   tick fill model. Validate with walk-forward. (Gets us honest signal proposers.)
2. **Stage 1 — offline/batch RL:** train the risk-manager on logged + historical episodes with
   **Conservative Q-Learning (CQL)** or behavior-cloning warm start. Safe, no live risk, cheap.
3. **Stage 2 — on-policy in sim:** **PPO** (stable-baselines3) in the tick-replay env, thousands
   of episodes, CPU-friendly. This is the main training.
4. **Stage 3 — paper live:** deploy the trained policy on Tradovate **demo** via the live runner;
   compare live behavior to sim (parity check).
5. **Stage 4 — eval attempt:** only after out-of-sample expectancy is proven. Jay's call, Jay's money.

---

## 6. Tech stack & cost

- **Python 3.11 or 3.12 venv** (not 3.14 — `gymnasium`/`stable-baselines3` lag on 3.14). I'll set
  this up isolated; your existing 3.14 stays untouched.
- Libs: `databento`, `gymnasium`, `stable-baselines3`, `pandas`, `pyarrow`, `xgboost`, Tradovate
  client. All free/open-source.
- Training: **local CPU** on your PC — free. (GPU not needed for this scale.)

| Item | Cost |
|---|---|
| Dukascopy historical tick | **$0** (no account, no card) |
| Tradovate data + demo execution | $0 (with account) |
| Compute (local) | $0 |
| Libraries | $0 |
| **Total to a working, validated sim + paper agent** | **$0** |

(Tradeify account fees themselves are separate and are your existing cost, not part of the build.)

---

## 7. Roadmap

- **Phase 0 — foundation (no cost, no blockers, starting now):** DESIGN.md ✅; repo cleanup
  (delete stale `DayTrading_AI/` copy; fix signal-loss + dedupe bugs as interim safety);
  `prop_env.py` skeleton with the Tradeify rules + a synthetic/sample tick loader so it's
  testable immediately; unit tests that replay a known blow-up.
- **Phase 1 — real data:** Dukascopy loader → pull USA500/USATEC tick history → 1s parquet. *(no key, no blocker — starting now)*
- **Phase 2 — honest signals:** rebuild S1/S2/S3 no-lookahead + walk-forward validation.
- **Phase 3 — RL training:** offline warm start → PPO in the env → checkpointed policy.
- **Phase 4 — paper live:** Tradovate demo runner + sim/live parity check. *(needs Tradovate creds)*
- **Phase 5 — validation & go/no-go:** out-of-sample report; Jay decides on a real eval.

---

## 8. What I need from Jay (see chat for the short version)

**Nothing blocks Phases 0–3** — historical data is free/no-auth, training is local. The remaining
asks are only for the **live** phase (Phase 4) and can come later:

1. **Confirm Tradeify platform = Tradovate?** and whether API automation credentials are available
   → decides the execution client for Phase 4.
2. **Confirm Select variant** (standard = no daily limit, or "Select Daily" = $1,000) → one config flag.
3. **Rough PC specs** (CPU cores, RAM) → so I size the training loop sensibly.

## 9. Open decisions / config knobs

- Exact risk-budget numbers (§4) are starting points; tuned during training.
- Which strategies to keep live (all 3 per Jay). S2/S3 need the same no-lookahead rebuild.
- Reward weights (R_pass, R_blown, penalties) — tuned empirically.
- How much historical to pull (cost vs coverage) — start ~1 yr, expand if free credit allows.
