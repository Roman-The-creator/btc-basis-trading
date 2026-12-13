"""Demonstrate the four rules on the calibration interval, without fitting candidates."""
import csv
import json
from dataclasses import asdict
from datetime import datetime, timezone
from math import fsum
from pathlib import Path
from statistics import quantiles

from hourly import HOUR
from position import Costs
from strategies import LendingCosts, Rules, compare, volatility

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "btc-data" / "btc_backtest_hourly.csv"
START = datetime(2024, 1, 1, tzinfo=timezone.utc)
END = datetime(2024, 8, 15, tzinfo=timezone.utc)


def calibration_inputs(days=7):
    """The demo's 75th percentile is fixed from completed December observations."""
    history, rows = [], []
    expected = datetime(2023, 12, 1, tzinfo=timezone.utc)
    with DATA.open(encoding="utf-8", newline="") as src:
        for row in csv.DictReader(src):
            t = datetime.fromisoformat(row["hour_open_utc"])
            if t != expected or row["period"] != ("warmup" if t < START else "calibration"):
                raise ValueError(f"Unexpected calendar at {t}")
            if t < START:
                history.append(float(row["mark_close"]))
            else:
                rows.append(row)
            expected += HOUR
            if expected == END:
                break
    if expected != END:
        raise ValueError("Incomplete calibration data")
    # Including the final December close gives one window ending at Jan 1 00:00.
    # No January close enters this estimate.
    sigmas = volatility(history + [float(r["mark_close"]) for r in rows], days)
    prior = [x for x in sigmas[:len(history) + 1] if x is not None]
    if len(prior) < 2:
        raise ValueError("Insufficient history for the demo cutoff")
    cutoff = quantiles(prior, n=4, method="inclusive")[2]
    return rows, sigmas[len(history):], cutoff


def describe(path, capital):
    result = dict(final_usd=path[-1].balance, return_pct=100 * (path[-1].balance / capital - 1),
                  costs_usd=fsum(x.cost for x in path))
    if hasattr(path[0], "interest"):
        result["interest_usd"] = fsum(x.interest for x in path)
    else:
        events = [x.record for x in path if x.record]
        result.update(rebalances=sum(x.rebalanced for x in path),
                      funding_usd=fsum(r.funding_usd for r in events),
                      liquidation_hours=[r.time.isoformat() for r in events if r.liquidation])
    return result


def common_risk(paths, danger=.025):
    """Only observations with two live shorts before either order."""
    pairs = [(f.record.before, a.record.before)
             for f, a in zip(paths["fixed"], paths["adaptive"], strict=True)
             if f.record and a.record and f.record.before and a.record.before]
    return {
        "danger": danger,
        "common_checks": len(pairs),
        "fixed_danger_hours": sum(f.buffer <= danger for f, _ in pairs),
        "adaptive_danger_hours": sum(a.buffer <= danger for _, a in pairs),
    }


def trace_rows(paths, signals, cutoff):
    for i, sigma in enumerate(signals):
        row = dict(hour_open_utc=paths["fixed"][i].time.isoformat(), sigma_hourly=sigma,
                   high_vol=int(sigma > cutoff))
        for name, path in paths.items():
            p = path[i]
            row[name + "_end_usd"] = p.balance
            row[name + "_cost_usd"] = p.cost
            if name == "aave":
                row["aave_interest_usd"] = p.interest
                continue
            r = p.record
            pre = r.before if r else None
            after = r.after_order if r else None
            row[name + "_threshold"] = p.threshold
            row[name + "_alpha_before"] = pre.alpha if pre else None
            row[name + "_buffer_before"] = pre.buffer if pre else None
            row[name + "_alpha_after_order"] = after.alpha if after else None
            row[name + "_short_btc_after_order"] = -after.perp_btc if after else None
            row[name + "_funding_usd"] = r.funding_usd if r else 0
            row[name + "_order"] = r.order.action if r and r.order else None
            row[name + "_exit"] = r.exit_trade.action if r and r.exit_trade else None
            row[name + "_liquidation"] = r.liquidation.phase if r and r.liquidation else None
        yield row


def main():
    days, capital = 7, 10000.0
    rows, signals, cutoff = calibration_inputs(days)
    rules = Rules(cutoff=cutoff, raised=.07)
    costs, lending = Costs(), LendingCosts()
    paths = compare(rows, signals, rules, capital, costs, lending)
    report = {
        "purpose": "Stage 4 demonstration only. Parameters not selected.",
        "start_utc": START.isoformat(), "end_exclusive_utc": END.isoformat(),
        "hours": len(rows), "capital_usd": capital, "window_days": days,
        "cutoff_source": "December 2023 completed windows, inclusive 75th percentile",
        "high_vol_hours": sum(s > cutoff for s in signals), "rules": asdict(rules),
        "trading_costs": asdict(costs), "lending_costs": asdict(lending),
        "pre_order_risk": common_risk(paths),
        "results": {name: describe(path, capital) for name, path in paths.items()},
    }
    text = json.dumps(report, indent=2, allow_nan=False)
    (ROOT / "stage4_summary.json").write_text(text + "\n", encoding="utf-8")
    with (ROOT / "stage4_hourly.csv").open("w", encoding="utf-8", newline="") as dst:
        trace = trace_rows(paths, signals, cutoff)
        first = next(trace)
        writer = csv.DictWriter(dst, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(trace)
    print(text)


if __name__ == "__main__":
    main()
