"""One simulated BTC basis position. Units are BTC, dollars and decimal fractions."""
from dataclasses import dataclass
from datetime import datetime
from math import isclose, isfinite

from fractal.core.entities import (
    HyperliquidEntity, HyperliquidGlobalState, UniswapV3SpotEntity, UniswapV3SpotGlobalState,
)


@dataclass(frozen=True)
class Costs:
    # Scenario assumptions, per fill. Gas is in dollars per spot transaction.
    spot_fee: float = 0.0005
    perp_fee: float = 0.0005
    spot_slip: float = 0.0005
    perp_slip: float = 0.0005
    gas: float = 0.0

    def __post_init__(self):
        if not all(0 <= v < 1 for v in (self.spot_fee, self.perp_fee, self.spot_slip, self.perp_slip)):
            raise ValueError("Rates must be fractions in [0, 1)")
        if not isfinite(self.gas) or self.gas < 0:
            raise ValueError("Invalid gas")


@dataclass(frozen=True)
class State:
    spot_btc: float
    perp_btc: float
    spot_usd: float
    equity: float
    total: float
    alpha: float | None
    maintenance: float
    liq_price: float | None
    buffer: float | None


@dataclass(frozen=True)
class Trade:
    action: str
    btc: float                   # absolute quantity traded on spot
    spot_fill: float
    perp_fill: float | None
    spot_fee: float
    perp_fee: float
    spot_slippage: float
    perp_slippage: float
    gas: float
    basis_pnl: float             # execution quote versus mark, before slippage
    transfer: float              # net dollars sent from spot to margin

    @property
    def cost(self):
        return self.spot_fee + self.perp_fee + self.spot_slippage + self.perp_slippage + self.gas


@dataclass(frozen=True)
class Liquidation:
    phase: str
    trigger_mark: float
    equity_before_wipe: float
    maintenance: float
    short_btc: float


def positive(*values):
    if any(not isfinite(x) or x <= 0 for x in values):
        raise ValueError("Prices and capital must be finite and positive")


def check_tier(notional):
    if notional > 150_000_000:
        raise ValueError("Outside first BTC margin tier")


class BTCShort(HyperliquidEntity):
    def _check_liquidation(self):
        # Also count an exact touch when the inverse price formula rounds
        # equity a few ulps above maintenance. Only short positions are used.
        return super()._check_liquidation() or (
            self.size < 0 and self.global_state.mark_price >= self.liquidation_price
        )


class Position:
    """One isolated margin account plus spot. No external deposits after entry."""

    def __init__(self, capital: float, target: float = 0.173, costs: Costs = Costs()):
        positive(capital)
        if not 0 < target < 1 or capital <= costs.gas:
            raise ValueError("Invalid target or insufficient capital")
        self.target, self.costs = target, costs
        self.spot = UniswapV3SpotEntity(trading_fee=costs.spot_fee)
        self.hedge = BTCShort(trading_fee=costs.perp_fee, max_leverage=40)
        self.spot.action_deposit(capital)
        self.status = "cash"
        self.last_event = None
        self.liquidation = None

    def state(self) -> State:
        value = self.spot.balance + self.hedge.balance
        active = self.hedge.size != 0
        liq = self.hedge.liquidation_price if active else None
        return State(self.spot.internal_state.amount, self.hedge.size, self.spot.balance,
                     self.hedge.balance, value, self.hedge.balance / value if active else None,
                     self.hedge.maintenance_margin, liq,
                     liq / self.hedge.global_state.mark_price - 1 if active else None)

    def _active(self):
        if self.status != "active":
            raise ValueError("Position is not active")

    def _update(self, mark, rate, phase):
        """Only this path passes nonzero funding to fractal. Capture equity before its wipe."""
        self._active()
        h = self.hedge
        check_tier(abs(h.size) * mark)
        payment = -h.size * mark * rate
        equity = h.balance + h.size * (mark - h.global_state.mark_price) + payment
        size = h.size
        h.update_state(HyperliquidGlobalState(mark_price=mark, funding_rate=rate))
        if not h.size:
            self.liquidation = Liquidation(phase, mark, equity, abs(size) * mark / 80, size)
            self.status = "liquidated"
        elif not isclose(h.balance, equity, abs_tol=1e-8):
            raise ArithmeticError("Unexpected funding or mark P&L")
        return payment

    def mark(self, spot, mark, phase="mark"):
        positive(spot, mark)
        self._active()
        self.spot.update_state(UniswapV3SpotGlobalState(price=spot))
        self._update(mark, 0.0, phase)

    def settle(self, event: datetime, rate: float, oracle_proxy: float | None = None):
        """Pay the live position using the last completed mark as oracle proxy."""
        self._active()
        if event.utcoffset() is None or not isfinite(rate):
            raise ValueError("Funding needs a timezone and a finite rate")
        if self.last_event is not None and event <= self.last_event:
            raise ValueError("Duplicate or out-of-order funding")
        mark = self.hedge.global_state.mark_price
        proxy = mark if oracle_proxy is None else oracle_proxy
        positive(proxy)
        # fractal multiplies the rate by its current mark. Scale only its
        # funding input so we can use the proxy without moving the risk mark.
        payment = self._update(mark, rate * proxy / mark, "funding")
        self.last_event = event
        return payment

    def check_high(self, high):
        self._active()
        positive(high)
        if high >= self.hedge.liquidation_price:
            # Continuous crossing approximation. Do not execute at the candle high.
            self._update(self.hedge.liquidation_price, 0.0, "intrahour")

    def _perp_order(self, delta, fill):
        # fractal trades at its mark. Substitute the fill only during the order.
        # Calling update_state at the fill would create a fictitious liquidation check.
        state = self.hedge.global_state
        old_mark = state.mark_price
        try:
            state.mark_price = fill
            self.hedge.action_open_position(delta)
        finally:
            state.mark_price = old_mark

    def _verify(self, before, trade):
        after = self.state()
        if not isclose(after.total, before + trade.basis_pnl - trade.cost, abs_tol=1e-8):
            raise ArithmeticError("Self-financing check failed")
        if not isclose(after.spot_btc, -after.perp_btc, abs_tol=1e-12):
            raise ArithmeticError("Hedge mismatch")
        if self.status == "active" and not isclose(after.alpha, self.target, abs_tol=1e-10):
            raise ArithmeticError("Target missed")
        return trade

    def open(self, spot, mark, perp) -> Trade:
        if self.status != "cash":
            raise ValueError("Cannot reopen this episode")
        positive(spot, mark, perp)
        c, a = self.costs, self.target
        capital = self.spot.balance
        buy, sell = spot * (1 + c.spot_slip), perp * (1 - c.perp_slip)
        # fractal takes the spot purchase fee out of the dollar input.
        spend = buy / (1 - c.spot_fee)
        drag = spend - spot + mark - sell + sell * c.perp_fee
        q = (1 - a) * (capital - c.gas) / (spot + (1 - a) * drag)
        margin = capital - c.gas - q * spend
        check_tier(q * max(mark, sell))
        if (q < 1e-9 or margin - q * sell * c.perp_fee < q * sell / 40
                or margin + q * (sell - mark - sell * c.perp_fee) < q * mark / 40):
            raise ValueError("Position too small or initial leverage exceeds 40x")
        self.hedge.update_state(HyperliquidGlobalState(mark_price=mark))
        self.hedge.action_deposit(margin)
        self._perp_order(-q, sell)
        self.spot.update_state(UniswapV3SpotGlobalState(price=buy))
        self.spot.action_buy(q * spend)
        self.spot.action_withdraw(self.spot.internal_state.cash)
        self.spot.update_state(UniswapV3SpotGlobalState(price=spot))
        self.status = "active"
        trade = Trade("open", q, buy, sell, q * spend * c.spot_fee, q * sell * c.perp_fee,
                      q * (buy - spot), q * (perp - sell), c.gas, q * (perp - mark), margin)
        return self._verify(capital, trade)

    def reduce(self, perp) -> Trade | None:
        """Restore target by selling spot and buying back the same BTC quantity."""
        self._active()
        positive(perp)
        s, c, a = self.state(), self.costs, self.target
        if s.alpha >= a - 1e-12:
            return None
        spot, mark = self.spot.current_price, self.hedge.global_state.mark_price
        sell, buy = spot * (1 - c.spot_slip), perp * (1 + c.perp_slip)
        drag = spot - sell * (1 - c.spot_fee) + buy * (1 + c.perp_fee) - mark
        denom = spot - (1 - a) * drag
        if denom <= 0:
            raise ValueError("Unreachable target")
        q = (a * s.total - s.equity + (1 - a) * c.gas) / denom
        if s.spot_btc - q < 1e-9 or q * sell * (1 - c.spot_fee) <= c.gas:
            raise ValueError("Insufficient proceeds for rebalance")
        return self._sell(q, perp, "reduce")

    def close(self, perp) -> Trade:
        self._active()
        positive(perp)
        return self._sell(self.spot.internal_state.amount, perp, "close")

    def exit_liquidated(self, spot_close) -> Trade:
        if self.status != "liquidated":
            raise ValueError("No outstanding liquidation")
        positive(spot_close)
        self.spot.update_state(UniswapV3SpotGlobalState(price=spot_close))
        return self._sell(self.spot.internal_state.amount, None, "liquidation_exit")

    def _sell(self, q, perp, action):
        c, s = self.costs, self.state()
        spot, mark = self.spot.current_price, self.hedge.global_state.mark_price
        sell = spot * (1 - c.spot_slip)
        if q * sell * (1 - c.spot_fee) < c.gas:
            raise ValueError("Gas exceeds sale proceeds")
        self.spot.update_state(UniswapV3SpotGlobalState(price=sell))
        self.spot.action_sell(q)
        self.spot.action_withdraw(c.gas)
        self.spot.update_state(UniswapV3SpotGlobalState(price=spot))
        transfer = perp_fee = perp_slip = basis = 0.0
        buy = None
        if action == "reduce":
            transfer = self.spot.internal_state.cash
            self.spot.action_withdraw(transfer)
            self.hedge.action_deposit(transfer)
        if perp is not None:
            buy = perp * (1 + c.perp_slip)
            amount = q if action == "reduce" else -s.perp_btc
            self._perp_order(amount, buy)
            perp_fee = amount * buy * c.perp_fee
            perp_slip = amount * (buy - perp)
            basis = amount * (mark - perp)
        if action != "reduce":
            self.status = "closed"
        trade = Trade(action, q, sell, buy, q * sell * c.spot_fee, perp_fee,
                      q * (spot - sell), perp_slip, c.gas, basis, transfer)
        return self._verify(s.total, trade)
