"""
train_rl.py

Trains the drawdown-aware RL risk-manager with PPO against the Tradeify rules.

Walk-forward discipline: days are split chronologically into train / validation /
test. The agent NEVER sees validation or test days during training, and the test
set is touched exactly once, at the very end. Anything else would just be a
sophisticated way of fooling ourselves.

Run:
    python src/train_rl.py --timesteps 200000
    python src/train_rl.py --timesteps 500000 --instrument USATEC
    python src/train_rl.py --eval-only --model models/ppo_USA500.zip
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import asdict

import numpy as np

_SRC = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SRC)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from prop_env import EnvConfig, PropTradingEnv  # noqa: E402
from prop_rules import PropConfig  # noqa: E402

MODEL_DIR = os.path.join(_ROOT, "models")
LOG_DIR = os.path.join(_ROOT, "logs")


class _DummyVecShim:
    """
    Minimal stand-in so VecNormalize.load() can attach its saved statistics
    without us building a full vectorized env just to normalize observations.
    """

    def __init__(self, observation_space, action_space):
        self.observation_space = observation_space
        self.action_space = action_space
        self.num_envs = 1
        self.render_mode = None

    def __getattr__(self, name):
        raise AttributeError(name)


# ---------------------------------------------------------------------------
# Data splits
# ---------------------------------------------------------------------------

def split_days(
    days: list[str],
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> tuple[list[str], list[str], list[str]]:
    """Chronological walk-forward split. No shuffling — that would leak."""
    days = sorted(days)
    n = len(days)
    i_train = int(n * train_frac)
    i_val = int(n * (train_frac + val_frac))
    return days[:i_train], days[i_train:i_val], days[i_val:]


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(model, days: list[str], instrument: str, n_episodes: int = 50,
             deterministic: bool = True, label: str = "eval",
             vecnorm_path: str | None = None) -> dict:
    """
    Run the policy over `days` and report trading statistics.

    IMPORTANT: the policy is trained under VecNormalize, so observations must be
    normalized with the SAME statistics at evaluation time. Feeding raw observations
    to a model trained on normalized ones produces meaningless actions.
    """
    env = PropTradingEnv(instrument=instrument, days=days, seed=1234)

    # Load the observation normalizer used during training.
    normalizer = None
    if model is not None:
        path = vecnorm_path or os.path.join(MODEL_DIR, f"vecnorm_{instrument}.pkl")
        if os.path.exists(path):
            from stable_baselines3.common.vec_env import VecNormalize
            normalizer = VecNormalize.load(
                path, _DummyVecShim(env.observation_space, env.action_space)
            )
            normalizer.training = False
            normalizer.norm_reward = False
        else:
            print(f"    WARNING: {os.path.basename(path)} not found — "
                  f"evaluating on raw observations (results will be unreliable).")

    def _prep(obs):
        return normalizer.normalize_obs(obs) if normalizer is not None else obs

    pnls, trade_counts, statuses = [], [], []
    for ep in range(min(n_episodes, len(days))):
        obs, _ = env.reset(seed=1000 + ep)
        done = False
        while not done:
            if model is None:
                action = 0
            else:
                action, _ = model.predict(_prep(obs), deterministic=deterministic)
            obs, _r, term, trunc, info = env.step(int(action))
            done = term or trunc
        pnls.append(env.account.daily_pnl_history[-1])
        trade_counts.append(env.episode_trades)
        statuses.append(info.get("status", "active"))

    pnls_arr = np.array(pnls)
    wins = int((pnls_arr > 0).sum())
    gross_win = float(pnls_arr[pnls_arr > 0].sum())
    gross_loss = float(-pnls_arr[pnls_arr < 0].sum())

    stats = {
        "label": label,
        "episodes": len(pnls),
        "total_pnl": float(pnls_arr.sum()),
        "avg_daily_pnl": float(pnls_arr.mean()) if len(pnls_arr) else 0.0,
        "median_daily_pnl": float(np.median(pnls_arr)) if len(pnls_arr) else 0.0,
        "win_days": wins,
        "win_rate": wins / len(pnls) if pnls else 0.0,
        "avg_trades_per_day": float(np.mean(trade_counts)) if trade_counts else 0.0,
        "profit_factor": (gross_win / gross_loss) if gross_loss > 0 else float("inf"),
        "worst_day": float(pnls_arr.min()) if len(pnls_arr) else 0.0,
        "best_day": float(pnls_arr.max()) if len(pnls_arr) else 0.0,
        "blown": statuses.count("blown"),
    }
    return stats


def print_stats(s: dict) -> None:
    print(f"  --- {s['label']} ---")
    print(f"    Episodes         : {s['episodes']}")
    print(f"    Total PnL        : ${s['total_pnl']:+,.2f}")
    print(f"    Avg daily PnL    : ${s['avg_daily_pnl']:+,.2f}")
    print(f"    Median daily PnL : ${s['median_daily_pnl']:+,.2f}")
    print(f"    Winning days     : {s['win_days']}/{s['episodes']} "
          f"({s['win_rate']:.1%})")
    print(f"    Trades/day       : {s['avg_trades_per_day']:.1f}")
    print(f"    Profit factor    : {s['profit_factor']:.2f}")
    print(f"    Best / worst day : ${s['best_day']:+,.2f} / ${s['worst_day']:+,.2f}")
    print(f"    Accounts blown   : {s['blown']}")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(instrument: str, timesteps: int, n_envs: int = 4,
          seed: int = 0, resume: str | None = None):
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    all_days = PropTradingEnv.available_days(instrument)
    if len(all_days) < 30:
        raise RuntimeError(
            f"Only {len(all_days)} days of {instrument} data. "
            f"Let build_dataset.py download more before training."
        )

    train_days, val_days, test_days = split_days(all_days)
    print("=" * 64)
    print(f"  PPO training — {instrument}")
    print("=" * 64)
    print(f"  Total days : {len(all_days)}  ({all_days[0]} -> {all_days[-1]})")
    print(f"  Train      : {len(train_days)}  ({train_days[0]} -> {train_days[-1]})")
    print(f"  Validation : {len(val_days)}  ({val_days[0]} -> {val_days[-1]})")
    print(f"  Test (held): {len(test_days)}  ({test_days[0]} -> {test_days[-1]})")
    print(f"  Timesteps  : {timesteps:,}")
    print("=" * 64)

    def make_env(rank: int):
        def _init():
            env = PropTradingEnv(
                instrument=instrument, days=train_days, seed=seed + rank
            )
            return Monitor(env)
        return _init

    vec = DummyVecEnv([make_env(i) for i in range(n_envs)])
    vec = VecNormalize(vec, norm_obs=True, norm_reward=True, clip_obs=10.0)

    if resume and os.path.exists(resume):
        print(f"  Resuming from {resume}")
        model = PPO.load(resume, env=vec)
    else:
        model = PPO(
            "MlpPolicy",
            vec,
            learning_rate=3e-4,
            n_steps=1024,
            batch_size=256,
            n_epochs=10,
            gamma=0.995,          # long horizon: a day is ~1500 steps
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,        # encourage exploration early
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs={"net_arch": [128, 128]},
            verbose=1,
            seed=seed,
            tensorboard_log=LOG_DIR,
        )

    model.learn(total_timesteps=timesteps, progress_bar=False)

    model_path = os.path.join(MODEL_DIR, f"ppo_{instrument}")
    model.save(model_path)
    vec.save(os.path.join(MODEL_DIR, f"vecnorm_{instrument}.pkl"))
    print(f"\n  Saved -> {model_path}.zip")

    # ---- evaluate: baseline vs trained, on train and validation ----
    print("\n" + "=" * 64)
    print("  RESULTS")
    print("=" * 64)
    print_stats(evaluate(None, val_days, instrument, label="do-nothing baseline"))
    print()
    print_stats(evaluate(model, train_days, instrument, label="train (in-sample)"))
    print()
    print_stats(evaluate(model, val_days, instrument, label="VALIDATION (out-of-sample)"))
    print("=" * 64)
    print("  Test set left untouched — evaluate it only once, at the very end.")
    print("=" * 64)

    return model


def main():
    p = argparse.ArgumentParser(description="Train the RL risk-manager")
    p.add_argument("--instrument", default="USA500", choices=["USA500", "USATEC"])
    p.add_argument("--timesteps", type=int, default=200_000)
    p.add_argument("--n-envs", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", default=None)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--model", default=None)
    args = p.parse_args()

    if args.eval_only:
        from stable_baselines3 import PPO
        path = args.model or os.path.join(MODEL_DIR, f"ppo_{args.instrument}")
        days = PropTradingEnv.available_days(args.instrument)
        _tr, val, test = split_days(days)
        model = PPO.load(path)
        print_stats(evaluate(model, val, args.instrument, label="validation"))
        print()
        print_stats(evaluate(model, test, args.instrument, label="TEST (final)"))
        return

    train(args.instrument, args.timesteps, args.n_envs, args.seed, args.resume)


if __name__ == "__main__":
    main()
