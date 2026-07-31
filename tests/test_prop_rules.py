"""
test_prop_rules.py

Proves the Tradeify Select 50K rules are modeled correctly.

Run:  pytest tests/ -v
"""

import os
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from prop_rules import (  # noqa: E402
    AccountStatus,
    PropAccount,
    PropConfig,
    points_to_dollars,
)


# ---------------------------------------------------------------------------
# Baseline state
# ---------------------------------------------------------------------------

def test_initial_state():
    acct = PropAccount()
    assert acct.balance == 50_000
    assert acct.drawdown_floor == 48_000     # 50,000 - 2,000
    assert acct.buffer_to_floor == 2_000
    assert acct.buffer_to_target == 3_000
    assert acct.status == AccountStatus.ACTIVE


# ---------------------------------------------------------------------------
# Trailing drawdown mechanics
# ---------------------------------------------------------------------------

def test_floor_trails_on_new_eod_peak():
    acct = PropAccount()
    acct.apply_trade(+500)
    acct.end_of_day()
    assert acct.balance == 50_500
    assert acct.drawdown_floor == 48_500     # trailed up by 500


def test_floor_does_not_trail_down_on_a_losing_day():
    acct = PropAccount()
    acct.apply_trade(+500)
    acct.end_of_day()                        # floor 48,500
    acct.apply_trade(-300)
    acct.end_of_day()                        # balance 50,200
    assert acct.balance == 50_200
    assert acct.drawdown_floor == 48_500     # unchanged — trails peak only


def test_intraday_drawdown_does_not_move_floor():
    """EOD trailing: intraday heat is irrelevant if we close green."""
    acct = PropAccount()
    acct.apply_trade(-1_500)                 # deep intraday hole
    acct.apply_trade(+1_700)                 # recovered before close
    acct.end_of_day()
    assert acct.balance == 50_200
    assert acct.status == AccountStatus.ACTIVE
    assert acct.drawdown_floor == 48_200


def test_floor_locks_permanently_at_52100():
    acct = PropAccount()
    acct.apply_trade(+2_100)
    acct.end_of_day()                        # balance 52,100 -> lock triggers
    assert acct.floor_locked is True
    assert acct.drawdown_floor == 50_100

    acct.apply_trade(+1_000)                 # further gains must NOT move floor
    acct.end_of_day()
    assert acct.drawdown_floor == 50_100


# ---------------------------------------------------------------------------
# Blowing the account
# ---------------------------------------------------------------------------

def test_account_blows_when_closing_at_or_below_floor():
    acct = PropAccount()
    acct.apply_trade(-2_000)                 # exactly at the floor
    acct.end_of_day()
    assert acct.status == AccountStatus.BLOWN


def test_breach_uses_old_floor_not_trailed_one():
    acct = PropAccount()
    acct.apply_trade(+1_000)
    acct.end_of_day()                        # floor 49,000
    acct.apply_trade(-2_100)                 # closes 48,900 < 49,000
    acct.end_of_day()
    assert acct.status == AccountStatus.BLOWN


def test_blown_account_ignores_further_trades():
    acct = PropAccount()
    acct.apply_trade(-2_500)
    acct.end_of_day()
    assert acct.status == AccountStatus.BLOWN
    before = acct.balance
    acct.apply_trade(+10_000)                # must be ignored
    assert acct.balance == before


# ---------------------------------------------------------------------------
# Passing
# ---------------------------------------------------------------------------

def test_cannot_pass_before_min_trading_days():
    """Hitting +$3,000 on day 1 must NOT pass — 3 trading days required."""
    acct = PropAccount()
    acct.apply_trade(+3_000)
    acct.end_of_day()
    assert acct.status == AccountStatus.ACTIVE   # target hit, but only 1 day


def test_passes_with_target_days_and_consistency():
    """Spread gains over 4 days so no day exceeds 40% of profit."""
    acct = PropAccount()
    for _ in range(4):
        acct.apply_trade(+800)               # 4 x 800 = 3,200 profit
        acct.end_of_day()
    assert acct.balance == 53_200
    assert acct.trading_days == 4
    assert acct.status == AccountStatus.PASSED


def test_consistency_rule_blocks_pass_on_one_big_day():
    """One day = 100% of profit -> violates the 40% rule -> no pass."""
    acct = PropAccount()
    acct.apply_trade(+50)
    acct.end_of_day()
    acct.apply_trade(+50)
    acct.end_of_day()
    acct.apply_trade(+3_000)                 # dominant day
    acct.end_of_day()
    assert acct.balance >= acct.config.target_balance
    assert acct.trading_days == 3
    assert acct.consistency_ok() is False
    assert acct.status == AccountStatus.ACTIVE


# ---------------------------------------------------------------------------
# Risk budget / sizing
# ---------------------------------------------------------------------------

def test_size_capped_by_risk_budget():
    acct = PropAccount()
    # $150 budget / $50 risk per contract -> 3 contracts
    assert acct.max_size_allowed(risk_per_contract=50.0) == 3
    # A single contract risking more than the budget -> 0
    assert acct.max_size_allowed(risk_per_contract=200.0) == 0


def test_size_shrinks_as_buffer_shrinks():
    acct = PropAccount()
    acct.apply_trade(-1_900)                 # buffer now $100
    # Never risk more than half the buffer -> $50 -> 1 contract at $40 risk
    assert acct.max_size_allowed(risk_per_contract=40.0) == 1
    assert acct.max_size_allowed(risk_per_contract=60.0) == 0


def test_self_daily_stop_halts_trading():
    acct = PropAccount()
    acct.apply_trade(-450)                   # past the $400 self stop
    assert acct.can_trade() is False


def test_daily_profit_cap_halts_trading():
    acct = PropAccount()
    acct.apply_trade(+1_100)                 # past the $1,000 cap
    assert acct.can_trade() is False


def test_select_daily_variant_loss_limit():
    cfg = PropConfig(daily_loss_limit=1_000.0, self_daily_stop=99_999.0)
    acct = PropAccount(config=cfg)
    acct.apply_trade(-999)
    assert acct.can_trade() is True
    acct.apply_trade(-2)
    assert acct.can_trade() is False


# ---------------------------------------------------------------------------
# THE REGRESSION TEST: Jay's real trade history
# ---------------------------------------------------------------------------

def _load_real_trade_pnls():
    """Chronological realized PnL (USD, 1 micro) from the live paper trade log."""
    import pandas as pd

    log = os.path.join(_ROOT, "data", "trade_log.csv")
    if not os.path.exists(log):
        pytest.skip("trade_log.csv not present")

    df = pd.read_csv(log, dtype=str)
    df = df[df["label"].isin(["0", "1"])].copy()
    df["pnl_points"] = pd.to_numeric(df["pnl_points"], errors="coerce")
    df["entry_time"] = pd.to_datetime(df["entry_time"], utc=True, errors="coerce")
    df = df.dropna(subset=["pnl_points", "entry_time"]).sort_values("entry_time")

    dpp = {"MES1": 5.0, "MNQ1": 2.0}
    df["pnl_usd"] = df["pnl_points"] * df["symbol"].map(dpp)
    return df[["entry_time", "pnl_usd"]]


def test_real_history_drawdown_exceeds_allowance():
    """
    THE core finding driving this rebuild.

    Jay's legacy strategy is net profitable (+$8,967 on 1 micro), and replayed in its
    actual historical order it happens to PASS — it made money early, locked the floor
    at $50,100, and then survived its losing runs.

    But that outcome is luck of ordering. Its true max drawdown from peak is ~$4,465
    realized (~$5,378 entry-ordered) — more than TWICE the $2,000 Tradeify allows.
    Had the losing run come first, the account is gone. A strategy that only survives
    because its wins happened to land first is not a strategy that passes evals.

    This test asserts the disqualifying fact (drawdown >> allowance), not the
    path-dependent outcome.
    """
    trades = _load_real_trade_pnls()
    equity = trades["pnl_usd"].cumsum()
    max_dd = float((equity - equity.cummax()).min())

    allowance = PropConfig().trailing_drawdown          # $2,000
    assert abs(max_dd) > allowance * 2, (
        f"Legacy max drawdown ${max_dd:,.0f} vs ${allowance:,.0f} allowance"
    )


def test_worst_case_ordering_blows_the_account():
    """
    Same trades, unlucky order (losses first). This is the risk the agent must be
    trained to survive — the account dies well before the wins arrive.
    """
    trades = _load_real_trade_pnls()
    acct = PropAccount()

    for pnl in sorted(trades["pnl_usd"].tolist()):      # worst-first
        acct.apply_trade(float(pnl))
        acct.end_of_day()
        if not acct.is_active:
            break

    assert acct.status == AccountStatus.BLOWN


def test_legacy_strategy_violates_overnight_rule():
    """
    Tradeify requires flat by 4:59 PM ET. The legacy strategy holds trades for ~1.15
    days on average — 74 of 198 closed trades span a session boundary. It is
    structurally incompatible with the rules, independent of profitability.
    """
    import pandas as pd

    log = os.path.join(_ROOT, "data", "trade_log.csv")
    if not os.path.exists(log):
        pytest.skip("trade_log.csv not present")

    df = pd.read_csv(log, dtype=str)
    df = df[df["label"].isin(["0", "1"])].copy()
    df["entry_time"] = pd.to_datetime(df["entry_time"], utc=True, errors="coerce")
    df["exit_time"] = pd.to_datetime(df["exit_time"], utc=True, errors="coerce")
    df = df.dropna(subset=["entry_time", "exit_time"])

    overnight = (df["exit_time"] - df["entry_time"]).dt.days >= 1
    assert overnight.sum() > 0, "expected legacy trades to breach the flat-by-close rule"


def test_points_to_dollars():
    assert points_to_dollars(10, "MES") == 50.0      # $5/pt
    assert points_to_dollars(10, "MNQ") == 20.0      # $2/pt
    assert points_to_dollars(10, "MES", 3) == 150.0
