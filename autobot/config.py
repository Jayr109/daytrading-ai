"""Central configuration: account rules, contracts, costs, paths and safety gates.

Every Tradeify number lives here so it can be checked in one place. Numbers marked
UNVERIFIED came from third-party summaries (Oct 2026) because Tradeify's help centre
refuses automated reads. The dashboard lists them under "Needs your confirmation".
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
# Everything the bot writes lives here. Kept OUT of OneDrive on purpose: research rewrites
# megabytes every few minutes, and a syncing folder locks files mid-write. Override with
# the AUTOBOT_STATE environment variable.
if os.environ.get("AUTOBOT_STATE"):
    STATE = Path(os.environ["AUTOBOT_STATE"])
elif os.name == "nt":
    STATE = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "autobot" / "state"
else:                                   # Linux server
    STATE = Path.home() / ".local" / "share" / "autobot" / "state"
STATE.mkdir(parents=True, exist_ok=True)
STATE.mkdir(exist_ok=True)
(STATE / "agents").mkdir(exist_ok=True)
(STATE / "forward").mkdir(exist_ok=True)
(STATE / "bars").mkdir(exist_ok=True)
(STATE / "journal").mkdir(exist_ok=True)

ET = "America/New_York"


# --------------------------------------------------------------------------- contracts
@dataclass(frozen=True)
class Contract:
    symbol: str
    dollars_per_point: float
    tick: float
    commission_rt: float      # round trip per contract, all-in exchange + clearing + platform
    proxy: str                # Dukascopy proxy folder used for historical bootstrap
    yahoo: str                # Yahoo continuous symbol used for free daily forward data
    tradingview: str


CONTRACTS = {
    "MES": Contract("MES", 5.0, 0.25, 1.50, "USA500", "MES=F", "CME_MINI:MES1!"),
    "MNQ": Contract("MNQ", 2.0, 0.25, 1.50, "USATEC", "MNQ=F", "CME_MINI:MNQ1!"),
}
SLIPPAGE_TICKS = 1            # per fill, both entry and exit (pessimistic)


# --------------------------------------------------------------------------- session
RTH_OPEN_MIN = 9 * 60 + 30    # minutes after midnight ET
LAST_ENTRY_MIN = 15 * 60 + 30
FLAT_BY_MIN = 15 * 60 + 55    # we flatten well before Tradeify's 4:59 PM ET cutoff


# --------------------------------------------------------------------------- Tradeify
@dataclass(frozen=True)
class TradeifySelect50K:
    # Evaluation
    start: float = 50_000.0
    profit_target: float = 3_000.0
    trailing_dd: float = 2_000.0                # end-of-day trailing
    lock_trigger: float = 52_100.0              # EOD balance that locks the floor
    locked_floor: float = 50_100.0
    consistency_pct: float = 0.40               # best day <= 40% of total profit (eval only)
    min_days: int = 3
    max_micros: int = 40                        # UNVERIFIED (50K = 4 minis / 40 micros)
    eval_max_days: int = 40                     # our cutoff: ~2 billing months of trading days
    eval_fee: float = 159.0                     # UNVERIFIED monthly eval price; edit to what you pay
    # Funded, Select Flex (chosen because it has no daily loss limit and the larger cap)
    flex_win_days: int = 5                      # winning days per payout cycle  (UNVERIFIED)
    flex_win_threshold: float = 150.0           # a winning day closes >= $150     (UNVERIFIED)
    flex_payout_share: float = 0.50             # may request 50% of profit        (UNVERIFIED)
    flex_payout_cap: float = 2_500.0            # per request, accounts after 2026-09-01 (UNVERIFIED)
    min_payout: float = 250.0                   # (UNVERIFIED)
    profit_split: float = 0.90                  # trader keeps 90%                  (UNVERIFIED)
    funded_horizon_days: int = 60               # how long we simulate a funded account
    microscalp_secs: int = 10                   # >50% of trades must be held >10 s (UNVERIFIED)


RULES = TradeifySelect50K()

UNVERIFIED_RULES = [
    "Eval price per attempt (set to $159; edit autobot/config.py eval_fee to what you pay)",
    "Max contracts on 50K Select (assumed 40 micros)",
    "Select Flex payout: 5 winning days of $150+, 50% of profit, $2,500 cap, $250 minimum, 90% split",
    "Floor locks at $50,100 on first payout or at $52,100 EOD",
    "Breach is checked intraday against that day's floor (we assume yes, the stricter case)",
    "Tradeify bot policy: personal, non-HFT bots allowed; you must own the strategy and may be asked "
    "to show it running on video; the same bot may not run at another prop firm",
]


# --------------------------------------------------------------------------- research
@dataclass
class ResearchConfig:
    population: int = 32
    survivors: int = 8
    # parallel research processes: AUTOBOT_WORKERS, else all cores but two (max 12)
    workers: int = field(default_factory=lambda: int(os.environ.get("AUTOBOT_WORKERS") or
                                                     max(1, min(12, (os.cpu_count() or 4) - 2))))
    train_frac: float = 0.60                    # chronological split of proxy days
    valid_frac: float = 0.20                    # fitness is measured here
    # the last 20% is the holdout, never used for selection
    candidate_every: int = 2                    # consider an entry every N minutes
    seed: int = 7


RESEARCH = ResearchConfig()


# --------------------------------------------------------------------------- live gate
@dataclass(frozen=True)
class LiveGate:
    """What a champion must show before real orders are even possible."""
    min_holdout_trades: int = 150
    max_holdout_pvalue: float = 0.05            # per-trade expectancy > 0, one-sided
    min_edge_over_random_pp: float = 10.0       # holdout pass rate minus random-entry pass rate
    min_forward_days: int = 20                  # real MES/MNQ days traded on paper after freezing
    min_forward_trades: int = 50                # ...with enough trades to tell skill from luck
    max_forward_pvalue: float = 0.10            # per-trade expectancy > 0 on those real days
    min_forward_expectancy: float = 0.0         # $ per trade on those days
    min_ev_per_attempt: float = 0.0             # expected payouts minus eval fee


GATE = LiveGate()


@dataclass
class LiveSettings:
    """Read from .env. Live orders need ALL of these, set by you."""
    enabled: bool = False                       # AUTOBOT_LIVE=true
    environment: str = "demo"                   # TRADOVATE_ENV=demo|live
    username: str = ""
    password: str = ""
    app_id: str = ""
    app_version: str = "1.0"
    cid: str = ""
    sec: str = ""
    account_spec: str = ""                      # the Tradeify account name in Tradovate
    max_micros: int = 3                         # hard ceiling regardless of what an agent asks for
    hard_daily_stop: float = 500.0              # bot stops for the day past this loss
    extra: dict = field(default_factory=dict)


def load_live_settings() -> LiveSettings:
    import os
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    g = os.environ.get
    return LiveSettings(
        enabled=g("AUTOBOT_LIVE", "false").lower() == "true",
        environment=g("TRADOVATE_ENV", "demo"),
        username=g("TRADOVATE_USERNAME", ""),
        password=g("TRADOVATE_PASSWORD", ""),
        app_id=g("TRADOVATE_APP_ID", ""),
        app_version=g("TRADOVATE_APP_VERSION", "1.0"),
        cid=g("TRADOVATE_CID", ""),
        sec=g("TRADOVATE_SEC", ""),
        account_spec=g("TRADOVATE_ACCOUNT", ""),
        max_micros=int(g("AUTOBOT_MAX_MICROS", "3")),
        hard_daily_stop=float(g("AUTOBOT_HARD_DAILY_STOP", "500")),
    )


# Create a file named STOP_TRADING in the project folder OR in the state folder and the bot
# goes flat and stops trading (research continues). The state-folder copy survives code
# updates on a server.
KILL_SWITCH = ROOT / "STOP_TRADING"
KILL_SWITCH_STATE = STATE / "STOP_TRADING"


def kill_switch_on(project_file: Path | None = None) -> bool:
    return (project_file or KILL_SWITCH).exists() or KILL_SWITCH_STATE.exists()
