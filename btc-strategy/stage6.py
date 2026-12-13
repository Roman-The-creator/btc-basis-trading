"""Run the frozen 2025 comparison. No fitting or parameter selection."""
import csv
import json
from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
from itertools import chain

from hourly import HOUR, Hour
from position import Costs
from strategies import LendingCosts, Rules, compare, run_basis
from stage4 import ROOT, DATA, trace_rows
from stage5 import read_inputs, signals
from stage6_metrics import basis_summary, comparison, performance, reconcile_lending, subperiods

OUT = ROOT / "results_2025"
FROZEN = "4f0f6f61b7a302383529c49112874de385fd86bc783dea2e806294f99589bcf0"


def load():
    raw = (ROOT / "stage5_frozen.json").read_bytes()
    # Normalize to the original Windows line endings even on an LF checkout.
    if sha256(raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")).hexdigest() != FROZEN:
        raise ValueError("Frozen configuration changed")
    cfg = json.loads(raw)
    groups, digest = read_inputs()
    if digest != cfg["input_rows_through_2024_sha256"]:
        raise ValueError("Pre-test data changed")
    start = datetime.fromisoformat(cfg["test_start_utc"])
    end = datetime.fromisoformat(cfg["test_end_exclusive_utc"])
    with DATA.open(encoding="utf-8", newline="") as src:
        rows = [r for r in csv.DictReader(src) if r["period"] == "test"]
    if len(rows) != (end - start) // HOUR or any(
        datetime.fromisoformat(row["hour_open_utc"]) != start + i * HOUR for i,row in enumerate(rows)
    ):
        raise ValueError("Incomplete test period")
    return cfg, groups, rows, start, end


def save(name, records):
    records = iter(records)
    first = next(records)
    with (OUT / name).open("w", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(first))
        writer.writeheader()
        writer.writerows(chain([first], records))


def pair(rows, sigmas, rule, capital, costs, venue):
    bars = [Hour.from_row(r, venue) for r in rows]
    return {"fixed": run_basis(bars, [rule.lower]*len(bars), capital, rule.target, costs),
            "adaptive": run_basis(bars, [rule.adaptive(v) for v in sigmas], capital, rule.target, costs)}


def hourly_table(paths, rows, sigmas, cutoff, venue):
    for i, record in enumerate(trace_rows(paths, sigmas, cutoff)):
        row = rows[i]
        record["mark_before"] = row["prev_mark_close"]
        record["mark_high"] = row["mark_high"]
        record["event_utc"] = row[venue + "_event_utc"]
        record["funding_rate"] = row[venue + "_rate"]
        for name in ("hold", "fixed", "adaptive"):
            r = paths[name][i].record
            record[name + "_requested"] = int(r.requested) if r and r.before else None
            record[name + "_funding_short_btc"] = r.funding_short_btc if r else 0
            record[name + "_short_btc_end"] = -r.end.perp_btc if r else 0
            record[name + "_alpha_end"] = r.end.alpha if r else None
        yield record


def trade_table(paths, scenario):
    for name in paths:
        if name == "aave":
            continue
        for p in paths[name]:
            r = p.record
            if not r:
                continue
            for trade in (r.order, r.exit_trade):
                if not trade:
                    continue
                liq = r.liquidation if trade.action == "liquidation_exit" else None
                yield dict(scenario=scenario, strategy=name, hour_open_utc=p.time.isoformat(),
                           **asdict(trade), cost_usd=trade.cost, phase=liq.phase if liq else None,
                           trigger_mark=liq.trigger_mark if liq else None,
                           equity_before_wipe=liq.equity_before_wipe if liq else None,
                           forced_short_btc=liq.short_btc if liq else None)


def first_difference(paths):
    for i,(f,a) in enumerate(zip(paths["fixed"], paths["adaptive"], strict=True)):
        if f.record and a.record and f.record.before and a.record.before:
            if f.record.requested != a.record.requested:
                return i
    return None


def episode_table(paths, rows, sigmas, source, index):
    # Compare both decisions and the subsequent 24 hours on the same UTC grid.
    for i in range(max(0, index-1), min(index+25, len(rows))):
        for name in ("fixed", "adaptive"):
            p = paths[name][i]
            r = p.record
            before = r.before if r else None
            after = r.after_order if r else None
            yield dict(source=source, offset_hours=i-index, hour_open_utc=p.time.isoformat(),
                       strategy=name, sigma_hourly=sigmas[i], threshold=p.threshold,
                       alpha_before=before.alpha if before else None,
                       buffer_before=before.buffer if before else None,
                       requested=r.requested if before else None, reduced=p.rebalanced,
                       alpha_after=after.alpha if after else None,
                       short_btc_after=-after.perp_btc if after else None,
                       funding_usd=r.funding_usd if r else 0, cost_usd=p.cost, end_usd=p.balance)


def scenario_row(label, days, cutoff, venue, multiplier, cfg, rows, paths, summary=None):
    if summary is None:
        summary = {k: basis_summary(v, rows, cfg, venue) for k,v in paths.items()}
    row = dict(scenario=label, days=days, cutoff_hourly=cutoff, funding=venue, cost_multiplier=multiplier,
               **comparison(paths, summary, cfg))
    for k in ("fixed", "adaptive"):
        for field in ("return_pct", "min_buffer_pct", "liquidations", "rebalances",
                      "funding_usd", "costs_usd", "rebalance_turnover_usd"):
            row[k + "_" + field] = summary[k][field]
    return row


def main():
    cfg, groups, rows, start, end = load()
    spec = cfg["descriptive_only"]
    days, capital, venue = spec["days"], cfg["capital_usd"], cfg["funding_venue"]
    costs, lending = Costs(**cfg["costs"]), LendingCosts(**cfg["lending_costs"])
    def policy(d):
        return Rules(cfg["signal"]["cutoffs_by_days"][str(d)], spec["raised"], cfg["lower"], cfg["target"])
    rule = policy(days)
    if rule.cutoff != spec["cutoff_hourly"] or cfg["signal"]["refit"]:
        raise ValueError("Control must have a fixed calibration cutoff")
    sigma = signals(groups["validation"], rows, days)
    paths = compare(rows, sigma, rule, capital, costs, lending, venue)
    stats = {k: basis_summary(paths[k], rows, cfg, venue) for k in ("hold", "fixed", "adaptive")}
    stats["aave"] = {**performance(paths["aave"], capital),
                     **reconcile_lending(start, end, capital, paths["aave"], lending)}
    scenarios = [scenario_row("base", days, rule.cutoff, venue, 1, cfg, rows, paths, stats)]
    trades = list(trade_table(paths, "base"))
    for label, d, exchange, multiplier in (
        ("double_cost", days, venue, 2), ("3d", 3, venue, 1), ("14d", 14, venue, 1),
        ("binance_funding", days, "binance", 1),
    ):
        altered = Costs(**{k: v*multiplier if k != "gas" else v for k,v in asdict(costs).items()})
        signal = sigma if d == days else signals(groups["validation"], rows, d)
        variant = pair(rows, signal, policy(d), capital, altered, exchange)
        scenarios.append(scenario_row(label, d, policy(d).cutoff, exchange, multiplier,
                                      cfg, rows, variant))
        trades.extend(trade_table(variant, label))

    source, example, bars, values = "test", paths, rows, sigma
    i = first_difference(paths)
    if i is None:
        source, bars = "calibration", groups["calibration"]
        values = signals(groups["warmup"], bars, days)
        example = pair(bars, values, rule, capital, costs, venue)
        i = first_difference(example)
    if i is None:
        raise ValueError("No illustration available")
    report = dict(start=start.isoformat(), end_exclusive=end.isoformat(), hours=len(rows),
                  status=cfg["status"], descriptive_only=spec, capital_usd=capital,
                  config_sha256=FROZEN, data_sha256=sha256(DATA.read_bytes()).hexdigest(),
                  results=stats, comparison=comparison(paths, stats, cfg),
                  example_source=source, example_hour=bars[i]["hour_open_utc"])
    OUT.mkdir(exist_ok=True)
    save("hourly.csv", hourly_table(paths, rows, sigma, rule.cutoff, venue))
    save("trades.csv", trades)
    save("periods.csv", subperiods(paths, sigma, rule.cutoff, cfg))
    save("scenarios.csv", scenarios)
    save("episode.csv", episode_table(example, bars, values, source, i))
    text = json.dumps(report, indent=2, allow_nan=False)
    (OUT / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
