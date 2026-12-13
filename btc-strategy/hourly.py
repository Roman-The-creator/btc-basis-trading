"""Hourly event order for the prepared BTC data. No threshold selection here."""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import isclose, isfinite
from typing import Callable

from position import Position, State, Trade, Liquidation, positive

HOUR = timedelta(hours=1)


@dataclass(frozen=True)
class Hour:
    time: datetime
    prev_spot: float
    prev_mark: float
    spot_open: float
    mark_open: float
    perp_open: float
    mark_high: float
    spot_close: float
    mark_close: float
    perp_close: float
    event: datetime | None
    rate: float | None

    @classmethod
    def from_row(cls, row, venue="hl"):
        if venue not in ("hl", "binance"):
            raise ValueError("Unknown funding source")
        status = row[venue + "_status"]
        if status != "event" and not (venue == "binance" and status == "not_scheduled"):
            raise ValueError("Missing or invalid funding observation")
        fields = ("prev_spot_close", "prev_mark_close", "spot_open", "mark_open",
                  "perp_trade_open", "mark_high", "spot_close", "mark_close", "perp_trade_close")
        event, rate = row[venue + "_event_utc"], row[venue + "_rate"]
        if bool(event) != (status == "event") or bool(rate) != bool(event):
            raise ValueError("Inconsistent funding fields")
        return cls(datetime.fromisoformat(row["hour_open_utc"]), *(float(row[k]) for k in fields),
                   datetime.fromisoformat(event) if event else None, float(rate) if rate else None)

    def __post_init__(self):
        positive(self.prev_spot, self.prev_mark, self.spot_open, self.mark_open,
                 self.perp_open, self.mark_high, self.spot_close, self.mark_close, self.perp_close)
        if self.time.tzinfo != timezone.utc or self.time != self.time.replace(minute=0, second=0, microsecond=0):
            raise ValueError("Expected UTC hour")
        if self.mark_high < max(self.mark_open, self.mark_close):
            raise ValueError("Mark high below open or close")
        if (self.event is None) != (self.rate is None):
            raise ValueError("Incomplete event")
        if self.event is not None and (not self.time <= self.event < self.time + HOUR
                                       or not isfinite(self.rate)):
            raise ValueError("Invalid funding event")


@dataclass(frozen=True)
class Record:
    time: datetime
    funding_time: datetime | None
    funding_short_btc: float
    funding_usd: float
    before: State | None         # after settlement, before orders
    requested: bool
    order: Trade | None
    after_order: State | None
    liquidation: Liquidation | None
    exit_trade: Trade | None
    end: State


class Episode:
    """One fresh position. A decision only receives the previous completed state."""

    def __init__(self, position: Position):
        if position.status != "cash":
            raise ValueError("Start a fresh episode")
        self.position = position
        self.last = None

    def step(self, bar: Hour, decide: Callable[[State], bool] | None = None,
             *, final=False) -> Record:
        p = self.position
        if p.status == "closed":
            raise ValueError("Episode finished")
        if self.last is not None:
            if bar.time != self.last.time + HOUR:
                raise ValueError("Duplicate or non-contiguous hour")
            if (not isclose(bar.prev_mark, self.last.mark_close)
                    or not isclose(bar.prev_spot, self.last.spot_close)):
                raise ValueError("Previous closes do not match")

        before = order = after = exit_trade = None
        requested = False
        funding = funding_size = 0.0
        if self.last is None:
            # At exact equality the event precedes the opening order.
            order = p.open(bar.spot_open, bar.mark_open, bar.perp_open)
        else:
            if bar.event == bar.time:
                funding_size = -p.hedge.size
                funding = p.settle(bar.event, bar.rate, bar.prev_mark)
            if p.status == "active":
                before = p.state()
                requested = bool(decide(before)) if decide is not None else False
                # A gap can liquidate the old position before the order fills.
                p.mark(bar.spot_open, bar.mark_open, "gap")
                if p.status == "active" and requested:
                    order = p.reduce(bar.perp_open)
        if p.status == "active":
            after = p.state()
            # A rate stamped even slightly later cannot affect the opening decision.
            if bar.event is not None and bar.event > bar.time:
                funding_size = -p.hedge.size
                funding = p.settle(bar.event, bar.rate, bar.prev_mark)
        if p.status == "active":
            p.check_high(bar.mark_high)
        if p.status == "active":
            p.mark(bar.spot_close, bar.mark_close, "close")
        if p.status == "liquidated":
            exit_trade = p.exit_liquidated(bar.spot_close)
        elif final:
            exit_trade = p.close(bar.perp_close)

        self.last = bar
        return Record(bar.time, bar.event, funding_size, funding, before, requested, order, after,
                      p.liquidation, exit_trade, p.state())
