"""Stage 4. Decision rules and comparable hourly paths on top of stage 3."""
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from math import expm1, fsum, isfinite, log, log1p, sqrt

from fractal.core.entities import SimpleLendingEntity, SimpleLendingGlobalState

from hourly import Episode, HOUR, Hour, Record
from position import Costs, Position, positive


def volatility(closes, days: int) -> list[float | None]:
    """Hourly sample std of log returns, indexed by decision hour, before its close."""
    if type(days) is not int or days < 1:
        raise ValueError("Window must be a positive number of whole days")
    n = 24 * days
    returns = deque(maxlen=n)
    result = []
    previous = None
    for close in closes:
        # Emit first. The current candle will only be visible at the next decision.
        if len(returns) == n:
            mean = fsum(returns) / n
            result.append(sqrt(fsum((r - mean) ** 2 for r in returns) / (n - 1)))
        else:
            result.append(None)
        positive(close)
        if previous is not None:
            returns.append(log(close / previous))
        previous = close
    return result


@dataclass(frozen=True)
class Rules:
    cutoff: float                 # hourly volatility, e.g. .005 = 0.5%
    raised: float
    lower: float = .045
    target: float = .173

    def __post_init__(self):
        if not isfinite(self.cutoff) or self.cutoff < 0:
            raise ValueError("Invalid volatility cutoff")
        if not 0 < self.lower < self.raised < self.target < 1:
            raise ValueError("Require 0 < lower < raised < target < 1")

    def adaptive(self, sigma: float) -> float:
        if sigma is None or not isfinite(sigma) or sigma < 0:
            raise ValueError("Missing or invalid volatility")
        return self.raised if sigma > self.cutoff else self.lower


def should_reduce(alpha: float, threshold: float | None) -> bool:
    # None denotes holding the original quantities. There is no upper trigger.
    return threshold is not None and alpha <= threshold


@dataclass(frozen=True)
class BasisPoint:
    time: datetime
    threshold: float | None
    record: Record | None        # None after the terminal liquidation hour
    balance: float

    @property
    def rebalanced(self):
        return bool(self.record and self.record.order and self.record.order.action == "reduce")

    @property
    def cost(self):
        if self.record is None:
            return 0.0
        return sum(t.cost for t in (self.record.order, self.record.exit_trade) if t)


def run_basis(bars: list[Hour], thresholds, capital: float, target: float, costs: Costs):
    """Run a fresh isolated episode. Keep the exit cash flat after liquidation."""
    if not bars or len(bars) != len(thresholds):
        raise ValueError("Expected one decision threshold per hour")
    episode = Episode(Position(capital, target, costs))
    points = []
    for i, (bar, threshold) in enumerate(zip(bars, thresholds)):
        if i and bar.time != bars[i-1].time + HOUR:
            raise ValueError("Non-contiguous calendar")
        if threshold is not None and not 0 < threshold < target:
            raise ValueError("Threshold must be below target")
        if episode.position.status == "closed":
            points.append(BasisPoint(bar.time, None, None, points[-1].balance))
            continue
        record = episode.step(bar, lambda s: should_reduce(s.alpha, threshold),
                              final=i == len(bars) - 1)
        points.append(BasisPoint(bar.time, threshold, record, record.end.total))
    return points


@dataclass(frozen=True)
class LendingCosts:
    entry_usd: float = 0.0
    exit_usd: float = 0.0

    def __post_init__(self):
        if not all(isfinite(x) and x >= 0 for x in (self.entry_usd, self.exit_usd)):
            raise ValueError("Invalid lending costs")


@dataclass(frozen=True)
class DepositPoint:
    time: datetime
    balance: float
    interest: float
    cost: float


def _accrue(account, apy_percent, duration):
    if not isfinite(apy_percent) or apy_percent <= -100:
        raise ValueError("Invalid Aave APY")
    years = duration.total_seconds() / (365 * 86400)
    rate = expm1(log1p(apy_percent / 100) * years)
    account.update_state(SimpleLendingGlobalState(collateral_price=1.0, lending_rate=rate))


def run_lending(rows, capital: float, costs: LendingCosts = LendingCosts()):
    """Passive USDC, exact time under each APY. One deposit and one withdrawal."""
    positive(capital)
    if not rows or capital <= costs.entry_usd:
        raise ValueError("Empty calendar or insufficient deposit")
    account = SimpleLendingEntity()
    account.action_deposit(capital - costs.entry_usd)
    points = []
    last_snapshot = None
    for i, row in enumerate(rows):
        start = datetime.fromisoformat(row["hour_open_utc"])
        end = start + HOUR
        if i and start != points[-1].time + HOUR:
            raise ValueError("Non-contiguous lending calendar")
        asof = datetime.fromisoformat(row["aave_asof_utc"])
        apy = float(row["aave_apy_percent"])
        if asof > start or (i and asof != start and (asof, apy) != last_snapshot):
            raise ValueError("Future or inconsistent Aave snapshot")
        before = account.internal_state.collateral
        stamp = row["aave_update_utc"]
        if bool(stamp) != bool(row["aave_update_apy_percent"]):
            raise ValueError("Incomplete Aave update")
        if stamp:
            update = datetime.fromisoformat(stamp)
            if not start < update < end:
                raise ValueError("Aave update outside the hour")
            _accrue(account, apy, update - start)
            asof, apy = update, float(row["aave_update_apy_percent"])
            _accrue(account, apy, end - update)
        else:
            _accrue(account, apy, HOUR)
        last_snapshot = asof, apy
        balance = account.balance
        interest = balance - before
        fee = costs.entry_usd if not i else 0.0
        if i == len(rows) - 1:
            if balance < costs.exit_usd:
                raise ValueError("Insufficient funds for withdrawal")
            account.action_withdraw(balance)
            balance -= costs.exit_usd
            fee += costs.exit_usd
        points.append(DepositPoint(start, balance, interest, fee))
    return points


def compare(rows, signals, rules: Rules, capital=10000.0, costs=Costs(),
            lending_costs=LendingCosts(), venue="hl"):
    """Same dates, inputs, execution, target and capital. No parameter fitting."""
    if len(rows) != len(signals):
        raise ValueError("Expected one volatility signal per row")
    bars = [Hour.from_row(row, venue) for row in rows]
    schedules = {
        "hold": [None] * len(bars),
        "fixed": [rules.lower] * len(bars),
        "adaptive": [rules.adaptive(sigma) for sigma in signals],
    }
    paths = {name: run_basis(bars, schedule, capital, rules.target, costs)
             for name, schedule in schedules.items()}
    paths["aave"] = run_lending(rows, capital, lending_costs)
    return paths
