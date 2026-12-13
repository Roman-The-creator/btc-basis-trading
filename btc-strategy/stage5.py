"""Calibrate on Jan–Aug 2024, validate on Sep–Dec 2024, then freeze the decision."""
import csv
import json
from dataclasses import asdict
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
from math import fsum
from statistics import quantiles

from hourly import HOUR, Hour
from position import Costs
from stage4 import DATA, ROOT, START, END, common_risk
from strategies import LendingCosts, Rules, run_basis, volatility

WINDOWS = (3, 7, 14)
RAISED = (.05, .06, .07, .08, .09)
CAPITAL, LOWER, TARGET = 10000., .045, .173
THETA, DANGER = 1 / 80, .025
COSTS = Costs()
VALIDATION = datetime(2024, 9, 1, tzinfo=timezone.utc)
TEST = datetime(2025, 1, 1, tzinfo=timezone.utc)
PERIODS = {"calibration": (START, END), "validation": (VALIDATION, TEST)}
CONTROL = (7, .07)


def read_inputs(file=DATA):
    """Stop at the last 2024 row. Only use price history in unscored intervals."""
    intervals = [(datetime(2023, 12, 1, tzinfo=timezone.utc), START, "warmup"),
                 (START, END, "calibration"), (END, VALIDATION, "excluded"),
                 (VALIDATION, TEST, "validation")]
    groups = {}
    digest = sha256()
    with file.open(encoding="utf-8", newline="") as src:
        reader = csv.DictReader(src)
        for start, end, label in intervals:
            rows = []
            for i in range((end - start) // HOUR):
                row = next(reader, None)
                t = start + i * HOUR
                if (not row or row["period"] != label
                        or datetime.fromisoformat(row["hour_open_utc"]) != t):
                    raise ValueError(f"Bad calendar at {t}")
                digest.update(json.dumps(row, sort_keys=True).encode())
                rows.append(row)
            groups[label] = rows
    return groups, digest.hexdigest()


def signals(history, rows, days):
    needed = 24 * days + 1
    if len(history) < needed:
        raise ValueError("Insufficient warmup")
    if float(history[-1]["mark_close"]) != float(rows[0]["prev_mark_close"]):
        raise ValueError("Wrong boundary close")
    closes = [float(r["mark_close"]) for r in history[-needed:] + rows]
    return volatility(closes, days)[needed:]


def fit(history, calibration):
    series = {d: signals(history, calibration, d) for d in WINDOWS}
    cutoffs = {d: quantiles(values, n=4, method="inclusive")[2]
               for d, values in series.items()}
    return series, cutoffs


def liquidation_bound(rows):
    # At maintenance E = theta*Q*mark, alpha = E / (E + Q*spot).
    # Independent candle extremes give a conservative bound on mark/spot.
    ratio = max(max(float(r["prev_mark_close"]) / float(r["prev_spot_close"]),
                    float(r["mark_high"]) / float(r["spot_low"])) for r in rows)
    bound = THETA * ratio / (1 + THETA * ratio)
    if not bound < LOWER < min(RAISED) <= max(RAISED) < TARGET:
        raise ValueError("Invalid liquidation/trigger/target ordering")
    return bound


def metrics(path):
    trades = [t for p in path if p.record for t in (p.record.order, p.record.exit_trade) if t]
    def turnover(t):
        return t.btc * (t.spot_fill + (t.perp_fill or 0))
    return dict(
        final_usd=path[-1].balance,
        net_pnl_usd=path[-1].balance - CAPITAL,
        return_pct=100 * (path[-1].balance - CAPITAL) / CAPITAL,
        liquidations=sum(p.record.liquidation is not None for p in path if p.record),
        rebalances=sum(p.rebalanced for p in path),
        turnover_usd=fsum(turnover(t) for t in trades),
        rebalance_turnover_usd=fsum(turnover(t) for t in trades if t.action == "reduce"),
        costs_usd=fsum(t.cost for t in trades),
        funding_usd=fsum(p.record.funding_usd for p in path if p.record),
    )


def compare_pair(risk, fixed, candidate):
    n = risk["common_checks"]
    f, a = risk["fixed_danger_hours"], risk["adaptive_danger_hours"]
    checks = {
        "risk_ok": n > 0 and a < f,
        "liquidations_ok": candidate["liquidations"] <= fixed["liquidations"],
        "return_ok": candidate["final_usd"] >= fixed["final_usd"],
    }
    return {
        **risk,
        "fixed_danger_pct": 100 * f / n if n else None,
        "adaptive_danger_pct": 100 * a / n if n else None,
        "delta_pp": 100 * (candidate["final_usd"] - fixed["final_usd"]) / CAPITAL,
        **checks, "passed": all(checks.values()),
    }


def evaluate(period, rows, series, cutoffs):
    bound = liquidation_bound(rows)
    bars = [Hour.from_row(r) for r in rows]
    fixed = run_basis(bars, [LOWER] * len(bars), CAPITAL, TARGET, COSTS)
    baseline = metrics(fixed)
    table = []
    for days in WINDOWS:
        values = series[days]
        high_hours = sum(x > cutoffs[days] for x in values)
        for raised in RAISED:
            rule = Rules(cutoffs[days], raised, LOWER, TARGET)
            thresholds = [rule.adaptive(x) for x in values]
            adaptive = run_basis(bars, thresholds, CAPITAL, TARGET, COSTS)
            result = metrics(adaptive)
            risk = common_risk(dict(fixed=fixed, adaptive=adaptive), DANGER)
            table.append(dict(period=period, days=days, lower=LOWER, raised=raised, target=TARGET,
                              cutoff_hourly=rule.cutoff, high_vol_hours=high_hours,
                              **compare_pair(risk, baseline, result), **result,
                              **{"fixed_" + k: v for k, v in baseline.items()}))
    return table, {"fixed": baseline, "max_liquidation_alpha_bound": bound}


def key(row):
    return row["days"], row["raised"]


def select(calibration, validation):
    eligible = {key(r) for r in calibration if r["passed"]}
    survivors = [r for r in validation if r["passed"] and key(r) in eligible]
    if not survivors:
        return None
    best = min(survivors, key=lambda r: (
        Fraction(r["adaptive_danger_hours"], r["common_checks"]), r["raised"], r["days"]))
    return key(best)


def specification(pair, cutoffs):
    if pair is None:
        return None
    days, raised = pair
    return {"days": days, "raised": raised, "cutoff_hourly": cutoffs[days]}


def freeze(tables, cutoffs, stats, digest):
    winner = select(tables["calibration"], tables["validation"])
    return {
        "status": "selected" if winner else "no_eligible_candidate",
        "selected": specification(winner, cutoffs),
        "descriptive_only": None if winner else specification(CONTROL, cutoffs),
        "test_start_utc": TEST.isoformat(), "test_end_exclusive_utc": "2026-01-01T00:00:00+00:00",
        "capital_usd": CAPITAL, "funding_venue": "hl", "prices": "Binance BTCUSDT",
        "lower": LOWER, "target": TARGET, "upper": None, "maintenance_fraction": THETA,
        "danger": DANGER, "return_tolerance_pp": 0.0,
        "costs": asdict(COSTS), "lending_costs": asdict(LendingCosts()),
        "signal": {"unit": "hourly log return, decimal", "ddof": 1, "quantile": .75,
                   "interpolation": "inclusive", "regime": "sigma > cutoff_hourly",
                   "cutoffs_by_days": cutoffs, "raised_grid": RAISED, "refit": False},
        "periods": {name: {"start_utc": left.isoformat(), "end_exclusive_utc": right.isoformat(),
                           "hours": (right - left) // HOUR, **stats[name],
                           "passed": [specification(key(r), cutoffs) for r in tables[name] if r["passed"]]}
                    for name, (left, right) in PERIODS.items()},
        "protocol": "stage5_protocol.md", "input_rows_through_2024_sha256": digest,
    }


def main():
    groups, digest = read_inputs()
    train, cutoffs = fit(groups["warmup"], groups["calibration"])
    tables, stats = {}, {}
    tables["calibration"], stats["calibration"] = evaluate(
        "calibration", groups["calibration"], train, cutoffs)
    validation = {d: signals(groups["excluded"], groups["validation"], d) for d in WINDOWS}
    tables["validation"], stats["validation"] = evaluate(
        "validation", groups["validation"], validation, cutoffs)
    config = freeze(tables, cutoffs, stats, digest)
    text = json.dumps(config, indent=2, allow_nan=False) + "\n"
    with (ROOT / "stage5_candidates.csv").open("w", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(tables["calibration"][0]))
        writer.writeheader()
        for results in tables.values():
            writer.writerows(results)
    (ROOT / "stage5_frozen.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
