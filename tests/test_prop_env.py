"""
test_prop_env.py

Guards the properties that make the environment trustworthy: no lookahead,
honest fills, respected risk budget, and no overnight positions.

Run:  pytest tests/ -v
"""

import os
import sys
import warnings

import numpy as np
import pytest

warnings.filterwarnings("ignore")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from prop_env import (  # noqa: E402
    ACTION_CLOSE,
    ACTION_HOLD,
    ACTION_LONG,
    ACTION_SHORT,
    PropTradingEnv,
)
from prop_rules import PropConfig  # noqa: E402

pytestmark = pytest.mark.skipif(
    not PropTradingEnv.available_days("USA500"),
    reason="no downloaded bar data yet",
)


@pytest.fixture
def env():
    return PropTradingEnv(instrument="USA500", seed=123)


# ---------------------------------------------------------------------------
# API / shape
# ---------------------------------------------------------------------------

def test_reset_returns_valid_obs(env):
    obs, info = env.reset(seed=1)
    assert obs.shape == (18,)
    assert obs.dtype == np.float32
    assert np.isfinite(obs).all()
    assert "day" in info


def test_gymnasium_api_compliance():
    from gymnasium.utils.env_checker import check_env
    check_env(PropTradingEnv(instrument="USA500", seed=1), skip_render_check=True)


def test_observation_always_finite(env):
    env.reset(seed=2)
    rng = np.random.default_rng(2)
    for _ in range(300):
        obs, r, term, trunc, _ = env.step(int(rng.integers(4)))
        assert np.isfinite(obs).all(), "non-finite value leaked into observation"
        assert np.isfinite(r)
        if term or trunc:
            break


# ---------------------------------------------------------------------------
# THE property that matters most: no lookahead
# ---------------------------------------------------------------------------

def test_observation_uses_only_past_bars(env):
    """
    The observation at step i must be reproducible from bars[:i+1] alone.
    Mutating every future bar must not change the current observation.
    """
    env.reset(seed=3)
    for _ in range(50):
        env.step(ACTION_HOLD)

    obs_before = env._observe().copy()

    # Corrupt the entire future.
    future = env._bars.index[env.i + 1:]
    env._bars.loc[future, ["open", "high", "low", "close"]] *= 3.0

    obs_after = env._observe()
    np.testing.assert_array_equal(
        obs_before, obs_after,
        err_msg="observation changed when future bars changed — LOOKAHEAD BUG",
    )


def test_entry_price_not_better_than_market(env):
    """Slippage must always work against us on entry."""
    env.reset(seed=4)
    for _ in range(200):
        price = float(env._bars["close"].iloc[env.i])
        _, _, term, trunc, info = env.step(ACTION_LONG)
        if "entered" in info:
            assert info["entered"]["price"] >= price, "long filled better than market"
            break
        if term or trunc:
            pytest.skip("no entry occurred")


# ---------------------------------------------------------------------------
# Risk budget
# ---------------------------------------------------------------------------

def test_position_size_within_risk_budget(env):
    env.reset(seed=5)
    cfg = env.prop_config
    rng = np.random.default_rng(5)
    for _ in range(1500):
        _, _, term, trunc, info = env.step(int(rng.choice([0, 1, 2, 3])))
        if env.position != 0:
            size = abs(env.position)
            assert size <= cfg.max_contracts_self
            risk = (abs(env.entry_price - env.stop_price)
                    * env.cspec["dollars_per_point"] * size)
            # Allow a small tolerance for tick rounding.
            assert risk <= cfg.max_risk_per_trade * 1.05, f"risk ${risk:.0f} over budget"
        if term or trunc:
            break


def test_no_trades_after_daily_stop(env):
    """Once the self-imposed daily stop is breached, no new position may open."""
    env.reset(seed=6)
    env.account.apply_trade(-env.prop_config.self_daily_stop - 1)
    assert env.account.can_trade() is False

    for _ in range(100):
        _, _, term, trunc, _ = env.step(ACTION_LONG)
        assert env.position == 0, "opened a position after the daily stop"
        if term or trunc:
            break


# ---------------------------------------------------------------------------
# Tradeify hard rules
# ---------------------------------------------------------------------------

def test_always_flat_at_episode_end(env):
    """Tradeify forbids overnight positions — the episode must end flat."""
    rng = np.random.default_rng(7)
    for ep in range(5):
        env.reset(seed=10 + ep)
        done = False
        while not done:
            a = int(rng.choice([0, 1, 2, 3], p=[0.8, 0.08, 0.08, 0.04]))
            _, _, term, trunc, _ = env.step(a)
            done = term or trunc
        assert env.position == 0, "episode ended holding a position"


def test_episode_ends_before_close_deadline(env):
    env.reset(seed=8)
    done = False
    while not done:
        _, _, term, trunc, _ = env.step(ACTION_HOLD)
        done = term or trunc
    et = env._bars.index[env.i].tz_convert("America/New_York")
    assert (et.hour, et.minute) <= (15, 56), f"ran past the flat deadline: {et}"


# ---------------------------------------------------------------------------
# Economic honesty
# ---------------------------------------------------------------------------

def test_random_agent_loses_money():
    """
    The null hypothesis. Costs (spread, slippage, commission) must make random
    trading unprofitable. If this ever passes, the simulator is lying.
    """
    env = PropTradingEnv(instrument="USA500", seed=99)
    rng = np.random.default_rng(99)
    total = 0.0
    n = 8
    for ep in range(n):
        env.reset(seed=200 + ep)
        done = False
        while not done:
            a = int(rng.choice([0, 1, 2, 3], p=[0.90, 0.04, 0.04, 0.02]))
            _, _, term, trunc, _ = env.step(a)
            done = term or trunc
        total += env.account.daily_pnl_history[-1]

    assert total < 0, f"random agent made ${total:,.0f} — simulator too generous"


def test_immediate_close_costs_money(env):
    """Enter and exit instantly: must lose the spread + commission, never gain."""
    env.reset(seed=9)
    for _ in range(300):
        _, _, term, trunc, info = env.step(ACTION_LONG)
        if "entered" in info:
            _, _, _, _, info2 = env.step(ACTION_CLOSE)
            if "exited" in info2:
                assert info2["exited"]["pnl"] < 0, "round-trip with no move was profitable"
            return
        if term or trunc:
            break
    pytest.skip("no entry occurred")
