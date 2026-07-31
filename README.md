# DayTrading AI

> **Status: honest snapshot as of 2026-07-25.** This README was written *with* Jay to
> capture (a) what this system is *supposed* to be, (b) what it *actually* does right now,
> and (c) the gap between the two. Sections marked **🟡 JAY — CONFIRM** need your decision.

---

## 1. What this is *supposed* to be (the vision)

Jay's words: *"An ML model that places trades in real time without my input, and learns
from the trades it makes. I want this to eventually develop into an automated strategy
that learns from its own mistakes."*

The end goal:
1. Connects to live market data.
2. Decides trades on its own — no human in the loop.
3. Executes them (paper first, real money later).
4. **Learns from its own realized outcomes** and gets better over time.

That is a **reinforcement-learning-style autonomous trader**. Keep that target in mind —
it's the yardstick the rest of this document measures against.

---

## 2. What it *actually* is right now (the reality)

Right now it is a **supervised chart-pattern classifier with a paper-trade logbook and a
weekly retrain.** That is a legitimate and useful thing — but it is *not yet* the vision
above. Here is the real pipeline:

```
                 (weekly, Mon)                         (hourly, Mon–Fri)
   Yahoo Finance ──> raw CSVs ──> features.py ──> train.py ──> xgb_*.pkl model
        │                              │                            │
   backfill_yfinance.py          (SAME simulated labels)       signal_engine.py
                                                                    │
                                          scores the LAST 1H bar; if a wick-rejection
                                          pattern is present AND prob≥0.55 AND the EV
                                          gate passes ──> writes data/pending_signal.json
                                          and appends a row to data/trade_log.csv
                                                                    │
                                          ┌─────────────────────────┘
                                          ▼
                    A SCHEDULED CLAUDE AGENT (not the model!) wakes up hourly,
                    reads pending_signal.json, and tries to click Buy/Sell in the
                    TradingView desktop app via UI-automation tools.
```

### The three moving parts

| Part | Where | What it does |
|---|---|---|
| **Python engine** | `src/` | Fetches bars, builds features, trains models, generates signals, logs paper trades, checks TP/SL on open trades. |
| **Scheduled Claude agents** | `~/.claude/scheduled-tasks/` | 4 cron routines that *run* the Python and then drive TradingView's UI. **The "autonomy" lives here, not in the model.** |
| **TradingView** | local desktop app | Where paper orders are actually placed, by the agent clicking buttons. |

### The strategies
- **strategy1_wick_rejection** — 1H wick-rejection, MNQ1 + MES1. **This is the only one
  wired into live signals** (`signal_engine.py` hard-codes strategy 1).
- **strategy2_orb_retest** — 15M opening-range-breakout retest, MNQ1. Trained, **not used live.**
- **strategy3_zone_session** — 7AM zone + session levels, MES1. Trained, **not used live.**

### The scheduled routines
| Routine | Schedule | Purpose |
|---|---|---|
| `daytrading-hourly-signal` | hourly, Mon–Thu | run engine + place TV paper trades |
| `daytrading-signal-friday` | hourly, Fri 00:00–16:00 CST | same, Friday coverage |
| `daytrading-signal-sunday` | hourly, Sun 17:00–23:00 CST | same, Sunday globex open |
| `daytrading-monday-retrain` | Mon ~06:39 | backfill data + retrain models |

---

## 3. The gap — where reality falls short of the vision

These are the reasons the system "isn't doing what it's supposed to." Ranked by how much
they undercut the stated goal.

### 🔴 A. It does not actually "learn from its own mistakes" in any meaningful way
`retrain.py` rebuilds the **entire historical dataset** from the CSVs every week
(thousands of rows) and appends the ~176 real paper trades on top. The code itself admits
it: *"Historical data dominates … the feedback loop will strengthen over time."* The real
outcomes are <5% of the training data **and** they're labeled by the *same* forward-
simulation as the historical data — so they carry no new information the model didn't
already have. **Net effect: the weekly retrain produces essentially the same model.** The
"learns from its own trades" loop is, today, cosmetic.

### 🔴 B. The "autonomous trader" is really a cron'd LLM clicking a UI
The model never places a trade. It writes a JSON file, and a scheduled Claude agent reads
it and *manually drives the TradingView app*. That's fragile: it depends on TradingView
being open, logged in, on the right chart, with the UI in the expected state. When any of
that fails, the trade is silently dropped (see C).

### 🔴 C. Signals get lost — confirmed, not hypothetical
There is **one shared `pending_signal.json`**. The hourly routine runs MNQ1 first, then
MES1. If TradingView is unreachable during the MNQ1 step, the MES1 run **overwrites the
MNQ1 signal before it was ever placed.** Evidence is sitting in the data folder:
`pending_signal_backup_MNQ1_20260725T1844_LOST.json` literally says *"Overwritten by MES1
signal engine run before it could be placed."* There are 15 stale/lost/backup signal files
accumulated. This is a real bug and a direct answer to "it's not working right."

### 🟠 D. Training/serving skew in SL/TP
Training labels are simulated with **pattern-based** stops/targets (SL at the candle wick,
TP at the prior candle body). Live signals reuse the pattern's *risk:reward ratio* but
recompute the **stop distance from ATR** instead. So the probability the model outputs was
learned under slightly different exit rules than the ones the live trade actually uses. The
number the model reports isn't exactly the probability of the live trade winning.

### 🟠 E. Duplicate signals
The engine scores "the last completed 1H bar" but doesn't remember which bar it last acted
on. If two hourly runs happen before a new 1H bar closes (or Yahoo returns the same last
bar), it logs the **same trade twice**. The log has several identical
`(symbol, entry, tp)` triplets (one setup appears 4×). This inflates the trade count and
double-counts outcomes.

### 🟠 F. Data source is delayed retail data, not real-time futures
`yfinance` `ES=F`/`NQ=F` 1H bars are delayed, gap-prone, and are the continuous-contract
proxy — not the MES/MNQ micros, and not a true futures session clock. "Real time" is really
"hourly, on delayed Yahoo data."

### 🟡 G. Duplicated codebase
There are **two copies** of the source: `src/` (newer, the one the routines call) and
`DayTrading_AI/src/` (older, stale, and *different*). The stale copy is a foot-gun — easy to
edit the wrong one. Recommend deleting `DayTrading_AI/` after confirming nothing points at it.

### ⚪ H. Win rate is suspiciously exactly 50%
176 closed paper trades: exactly 88 wins / 88 losses. Avg win +113 pts, avg loss −83 pts,
net +2,689 pts. The point total looks positive, but (1) it's on delayed data with the
duplicate/lost-signal noise above, and (2) an *exact* 50/50 split warrants a proper
walk-forward backtest before trusting it. Paper points ≠ edge.

### 🔴 I. The strategy is structurally incompatible with a Tradeify $50K (measured 2026-07-26)
Replaying the real trade log at the **smallest possible size (1 micro)** against the actual
Tradeify Select 50K rules:

| Metric | Value | Tradeify limit | Verdict |
|---|---|---|---|
| Net profit | **+$8,967** | — | profitable ✅ |
| **Max drawdown from peak** | **−$4,465** (realized) / −$5,378 (entry-ordered) | **$2,000** | **2.2× over** ❌ |
| Avg hold time | **1.15 days** | flat by 4:59 PM ET | **74 of 198 trades held overnight** ❌ |
| Max simultaneous positions | **22** | risk budget ~1–3 | **wildly over** ❌ |

**Correction to an earlier claim:** I first said the −$3,566 losing streak "would have blown
the account." Replayed faithfully in its real order, it actually *passes* (+$8,967) — profits
landed early, the floor locked at $50,100, and it survived. But that's **luck of ordering**:
`tests/test_prop_rules.py::test_worst_case_ordering_blows_the_account` shows the same trades in
an unlucky order kill the account. A strategy that survives only because its wins happened to
come first is not one that reliably passes evals.

The *disqualifying* problems are the ones in the table: drawdown 2× the allowance, and **37% of
trades violate the hard no-overnight rule.** This is the clearest answer yet to "it's not doing
what it's supposed to" — and precisely what the RL risk-manager is designed to fix.

---

## 4. 🟡 JAY — CONFIRM: decisions only you can make

Please fill these in (or tell me and I'll edit this file):

1. **Real broker, eventually?** Which one — Tradovate / Rithmic / other? This determines
   whether we should replace the "LLM clicks TradingView" layer with a real order API.
   > _Your answer:_

2. **RL or supervised?** The vision says "learns from its own mistakes" (RL flavor), but the
   build is supervised. Do you want to actually move toward RL, or is "retrain weekly on
   accumulated labeled trades" good enough if we make the feedback actually count?
   > _Your answer:_

3. **One strategy or three?** Only strategy 1 trades live. Do you want 2 & 3 wired in, or
   were they experiments?
   > _Your answer:_

4. **Risk limits.** Max contracts, max concurrent trades, daily loss stop, per-trade size.
   None are enforced today. What are your limits?
   > _Your answer:_

5. **Paper for how long / what's the bar to go live?** e.g. "500 trades, positive expectancy
   on walk-forward, then real micros at 1 contract."
   > _Your answer:_

---

## 5. Suggested path forward (my recommendation, for your approval)

Smallest changes first, each independently valuable:

1. **Fix signal loss (C):** give each symbol its own signal file
   (`pending_signal_MNQ1.json`, `pending_signal_MES1.json`) so they can't overwrite each
   other. *(low effort, high value)*
2. **Dedupe (E):** stamp each signal with its bar timestamp; skip if that bar was already
   acted on. *(low effort)*
3. **Make feedback actually matter (A):** either weight real trades far higher, train a
   separate "live-outcome" model, or cap how much historical data dilutes them — and label
   feedback from *realized* fills, not re-simulation. *(medium)*
4. **Fix train/serve skew (D):** use the *same* SL/TP definition at training and serving.
   *(medium)*
5. **Walk-forward backtest (H):** prove edge out-of-sample before any real money. *(medium)*
6. **Replace UI-clicking with a broker/paper API (B):** removes the whole fragile TradingView
   automation layer. *(large — needs decision #1)*
7. **Delete stale `DayTrading_AI/` copy (G).** *(trivial, after confirmation)*

---

## 6. How to run it (current)

```bash
# one signal check (writes pending_signal.json + logs a paper trade if a signal fires)
python "src/signal_engine.py" --symbol MNQ1
python "src/signal_engine.py" --symbol MES1 --threshold 0.60

# just check open trades for TP/SL, no new signal
python "src/signal_engine.py" --symbol MNQ1 --check-only

# weekly maintenance
python "src/backfill_yfinance.py"      # pull latest bars
python "src/retrain.py"                # rebuild + retrain all models

# see the log
python "src/view_trades.py"
```

- **Models:** `models/xgb_strategy*.pkl` (+ matching `features_*.txt`)
- **Trade log:** `data/trade_log.csv`  (label: 1=TP hit, 0=SL hit, -1=still open)
- **Raw data:** `data/raw/{MNQ1,MES1}_{5M,15M,1H}.csv`

---

## 7. Roadmap (from PROJECT.md, annotated)

1. ✅ Data pipeline — built (yfinance, weekly backfill)
2. ✅ Model training — built (3 XGBoost classifiers)
3. 🟠 TradingView integration — works via UI automation, but fragile (see §3B/C)
4. 🟠 Paper trading engine — logs & auto-closes on TP/SL, but on delayed data w/ dupes
5. ❌ Strategy discovery / self-improvement — **not real yet** (see §3A)
6. ❌ Live execution — not started; needs broker decision (see §4.1)
