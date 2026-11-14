# DayTrading AI

A research rig for testing whether intraday futures strategies make money once hindsight
and trading costs are removed, plus a reinforcement-learning risk manager trained against
real prop-firm account rules.

It began as an XGBoost classifier for three chart setups on MES and MNQ micro futures.
The early backtests looked profitable. This repository is what came from checking that
result properly.

## Result

None of the three strategies has a measurable edge.

Each strategy was re-implemented as a streaming detector that sees only past data and
must commit while the candle is still forming. Every signal was then walked forward to
its stop or its target, with commission and slippage applied.

| Strategy | Signals | Dollars per trade |
|---|---|---|
| Wick rejection (1H) | 1,123 | −$1.22 |
| Opening-range breakout retest (15M) | 301 | −$4.37 |
| Zone and session levels | 310 | −$0.47 |
| **Combined** | **1,734** | **−$1.63** |

The combined expectancy is not distinguishable from zero: p = 0.408, with a 95%
confidence interval of −$5.49 to +$2.23 per trade. About twenty subgroups were tested
(direction, reward-to-risk band, risk size, setup strength, strategy by direction) and
none reached p < 0.05.

The earlier system had reported a 50% win rate and positive points on 176 paper trades.
The difference comes from three things the original pipeline got wrong:

- **Lookahead.** Its features used values that only exist once a candle has closed, so
  it learned which entries looked good in hindsight.
- **Costs.** Commission and slippage were not applied.
- **A statistics error.** An interim analysis reported a 16.5% edge for the wick
  strategy. It derived the breakeven win rate from the mean planned reward-to-risk
  ratio (2.73), which a few outliers pulled far above the median (1.54). The corrected
  figures use realized dollars per trade.

A negative result measured correctly was the goal. It cost nothing to find, where a
funded evaluation account would have cost real money.

## How the measurement stays honest

- **No lookahead.** Reference levels come from completed bars only. Triggers are
  evaluated against the current price inside the forming bar, and detector state is
  updated one bar at a time so it cannot read ahead.
- **Pessimistic fills.** Entries fill at the next bar's open plus slippage. When one bar
  contains both the stop and the target, the stop is assumed to fill first.
- **Chronological splits.** Days are split into train, validation and test in time
  order, and the test set is used once.
- **Guard tests.** The suite includes a test that fails if the environment leaks future
  data and a test that a random agent loses money.

## What is in the repository

| Path | Purpose |
|---|---|
| `src/signals_rt.py` | Streaming, past-only detectors for the three strategies |
| `src/measure_edge.py` | Scores every signal to its stop or target and reports expectancy after costs |
| `src/prop_rules.py` | Tradeify Select $50K account rules: end-of-day trailing drawdown, drawdown lock, profit target, flat-by-close |
| `src/prop_env.py` | Gymnasium environment that replays one trading day per episode under those rules |
| `src/train_rl.py` | Trains and evaluates a PPO risk manager (take or skip, size, exit) in that environment |
| `src/data/dukascopy.py`, `build_dataset.py` | Downloads free tick history and caches it as daily parquet files |
| `src/data/tv_cdp.py`, `pull_futures.py` | Pulls CME futures bars with real traded volume from TradingView Desktop over its debugging port |
| `src/features.py`, `train.py`, `backtest.py`, `signal_engine.py`, `retrain.py` | The original XGBoost pipeline, kept for comparison |
| `tests/` | 31 tests covering the account rules and the environment |
| `docs/` | Design document, the original brief, and working notes from the rebuild |

## The prop-firm environment

The account rules are modeled separately from the trading environment so they can be
unit tested on their own. The key subtlety is that the $2,000 trailing drawdown follows
the peak end-of-day balance, not the intraday peak, and locks once the account is far
enough ahead.

Replaying the original system's paper-trade log against these rules showed why it could
not have been run on a funded account, even at the smallest position size:

| Metric | Measured | Limit |
|---|---|---|
| Maximum drawdown from peak | $4,465 | $2,000 |
| Trades held overnight | 74 of 198 | 0 |

The PPO agent trained on these strategies learned to stop trading, with a median of zero
trades per day. With no edge available, that is the correct policy.

## Data

Tick history comes from Dukascopy's public feed for two index instruments that track the
S&P 500 and Nasdaq 100. The measurements above use 795 sessions of the first and 386 of
the second. The files are about 3 GB and are not committed; `build_dataset.py`
rebuilds them.

These are index proxies, not the futures contracts, and their volume is synthetic.
`tv_cdp.py` was added to pull real futures bars with real volume. Re-running the edge
measurement on that data has not been done yet.

## Running it

Use Python 3.11 or 3.12.

```bash
pip install -r requirements.txt
```

Download tick history:

```bash
python src/data/build_dataset.py --all --start 2024-01-01 --end 2026-07-01
```

Measure the strategies:

```bash
python src/measure_edge.py --instrument USA500 --split
```

Train the risk manager:

```bash
python src/train_rl.py --timesteps 200000
```

Run the tests, which take about three minutes:

```bash
python -m pytest -q
```

## Limitations

- Results are on index proxies. They have not been confirmed on MES and MNQ data.
- Only three strategies were tested. The result says nothing about other ideas.
- The real-time detectors had to make choices the original chart-reading rules never
  specified, such as how far past a level counts as a wick. Different choices could
  give different signals.
- The original pipeline in `src/signal_engine.py` has known bugs, described in
  `docs/working-notes-2026-08.md`. It is kept as the baseline, not as working software.

This is a research project. Nothing here is trading advice.
