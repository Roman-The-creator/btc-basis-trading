"""Reproduce the short accounting examples and a 24-hour calibration smoke test."""
import csv
import json
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from itertools import islice
from pathlib import Path

from hourly import Episode, Hour
from position import Costs, Position

ROOT = Path(__file__).resolve().parent
FREE = Costs(0, 0, 0, 0)


def synthetic(i, start, end, high, rate=0.0):
    t = datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(hours=i)
    return Hour(t, start, start, start, start, start, high, end, end, end, t, rate)


def manual():
    case = Episode(Position(100, 0.25, FREE))
    return [
        case.step(synthetic(0, 10000, 11000, 11000)),
        case.step(synthetic(1, 11000, 11600, 11600)),
        case.step(synthetic(2, 11600, 11600, 11600), lambda s: True),
        case.step(synthetic(3, 11600, 11600, 11600, .0001)),
        case.step(synthetic(4, 11600, 11600, 11600, -.0001), final=True),
    ]


def stress(rebalance):
    case = Episode(Position(100, 0.25, FREE))
    start = case.step(synthetic(0, 10000, 11600, 11600))
    shock = synthetic(1, 11600, 11600, 14000, .0001)
    return [start, case.step(shock, lambda s: rebalance, final=True)]


def calibration_day():
    file = ROOT.parent / "btc-data" / "btc_backtest_hourly.csv"
    with file.open(encoding="utf-8", newline="") as src:
        rows = (r for r in csv.DictReader(src) if r["period"] == "calibration")
        bars = [Hour.from_row(r) for r in islice(rows, 24)]
    if len(bars) != 24 or bars[0].time != datetime(2024, 1, 1, tzinfo=timezone.utc):
        raise ValueError("Check calibration calendar")
    case = Episode(Position(10000))
    return [case.step(bar, final=i == 23) for i, bar in enumerate(bars)]


def detailed(record):
    data = asdict(record)
    for name in ("order", "exit_trade"):
        if data[name]:
            data[name]["cost"] = getattr(record, name).cost
    return data


if __name__ == "__main__":
    cases = {"manual": manual(), "shock_reduce": stress(True),
             "shock_hold": stress(False), "calibration_2024_01_01": calibration_day()}
    for name, records in cases.items():
        costs = sum(tr.cost for r in records for tr in (r.order, r.exit_trade) if tr)
        print(name, "funding", round(sum(r.funding_usd for r in records), 8),
              "costs", round(costs, 8), "liquidations", sum(r.liquidation is not None for r in records),
              "final USD", round(records[-1].end.total, 8))
    output = {name: [detailed(r) for r in records] for name, records in cases.items()}
    (ROOT / "stage3_log.json").write_text(
        json.dumps(output, indent=2, default=datetime.isoformat, allow_nan=False) + "\n",
        encoding="utf-8")
