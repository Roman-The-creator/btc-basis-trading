"""Annual accounting and risk diagnostics for the frozen out-of-sample run."""
import csv
from datetime import datetime
from math import fsum, isclose

from stage4 import DATA, common_risk
from stage5 import metrics


def reconcile_basis(rows, path, capital, venue):
    """Replay signed trades at frictionless quotes and mark the remaining inventory.

    One BTC short has a negative signed inventory. A sale contributes cash at
    execution and a liability at the current mark. Actual collateral transfers
    between the two accounts cancel within the portfolio.
    """
    spot_cash = perp_cash = funding = costs = wipe = qty = max_error = 0.
    expected = capital
    for row, point in zip(rows, path, strict=True):
        rec = point.record
        if not rec:
            if qty or not isclose(point.balance, expected, abs_tol=1e-7):
                raise ArithmeticError("Cash changed after exit")
            continue
        event = row[venue + "_event_utc"]
        rate = float(row[venue + "_rate"] or 0)
        at_boundary = event == row["hour_open_utc"]
        old_qty = qty
        for trade, suffix in ((rec.order, "open"), (rec.exit_trade, "close")):
            if not trade:
                continue
            sign = 1 if trade.action == "open" else -1
            q = sign * trade.btc
            spot_cash -= q * float(row["spot_" + suffix])
            if trade.perp_fill is not None:
                perp_cash += q * float(row["perp_trade_" + suffix])
            costs += trade.cost
            if suffix == "open":
                qty += q
        # A gap liquidation ends the short before any delayed payment.
        live = 0 if rec.liquidation and rec.liquidation.phase == "gap" else qty
        due = (old_qty if at_boundary else live) * rate * float(row["prev_mark_close"])
        if not isclose(rec.funding_usd, due, abs_tol=1e-8):
            raise ArithmeticError(f"Funding mismatch at {point.time}")
        funding += due
        if rec.liquidation:
            perp_cash -= qty * rec.liquidation.trigger_mark
            wipe += rec.liquidation.equity_before_wipe
        if rec.exit_trade:
            qty = 0.
        spot = spot_cash + qty * float(row["spot_close"])
        perp = perp_cash - qty * float(row["mark_close"])
        expected = capital + spot + perp + funding - costs - wipe
        max_error = max(max_error, abs(point.balance - expected))
        if max_error > 1e-6:
            raise ArithmeticError(f"Balance mismatch at {point.time}")
    if qty:
        raise ArithmeticError("Open inventory at end of test")
    return dict(spot_pnl_usd=spot, perp_pnl_usd=perp, funding_usd=funding,
                costs_usd=costs, liquidation_adjustment_usd=-wipe, max_error_usd=max_error)


def reconcile_lending(start, end, capital, path, costs):
    """Recompute from original Aave updates without hourly splitting or fractal."""
    balance = capital - costs.entry_usd
    last, apy = start, None
    with (DATA.parent / "aave_ethereum_usdc.csv").open(newline="", encoding="utf-8") as src:
        for row in csv.DictReader(src):
            t = datetime.fromisoformat(row["observation_utc"].replace("Z", "+00:00"))
            if t >= end:
                break
            if t > start:
                balance *= (1 + apy / 100) ** ((t - last).total_seconds() / 31536000)
                last = t
            apy = float(row["base_apy_percent"])
    balance *= (1 + apy / 100) ** ((end - last).total_seconds() / 31536000)
    error = abs(balance - costs.exit_usd - path[-1].balance)
    if error > 1e-6:
        raise ArithmeticError("Aave balance mismatch")
    return dict(interest_usd=fsum(p.interest for p in path), costs_usd=fsum(p.cost for p in path),
                final_error_usd=error)


def performance(path, initial):
    high, worst = initial, 0.
    for point in path:
        high = max(high, point.balance)
        worst = min(worst, point.balance / high - 1)
    final = path[-1].balance
    return dict(final_usd=final, net_pnl_usd=final - initial, return_pct=100 * (final / initial - 1),
                annualized_pct=100 * ((final / initial) ** (8760 / len(path)) - 1),
                max_drawdown_pct=100 * worst)


def checks(path, danger):
    pre = [p for p in path if p.record and p.record.before]
    minimum = min(pre, key=lambda x: x.record.before.buffer, default=None)
    count = sum(p.record.before.buffer <= danger for p in pre)
    return dict(checks=len(pre), danger_hours=count,
                danger_pct=100 * count / len(pre) if pre else None,
                min_buffer_pct=100 * minimum.record.before.buffer if minimum else None,
                min_buffer_hour_utc=minimum.time.isoformat() if minimum else None)


def basis_summary(path, rows, cfg, venue):
    initial = cfg["capital_usd"]
    stats = metrics(path)
    stats.update(performance(path, initial))
    stats.update(checks(path, cfg["danger"]))
    stats.update(reconcile_basis(rows, path, initial, venue))
    active = [p for p in path if p.record]
    stats["observed_hours"] = len(active)
    stats["last_observed_hour_utc"] = active[-1].time.isoformat()
    stats["liquidation_hours_utc"] = [p.time.isoformat() for p in active if p.record.liquidation]
    leverage = [-p.record.before.perp_btc * float(row["prev_mark_close"]) / p.record.before.equity
                for p, row in zip(path, rows, strict=True) if p.record and p.record.before]
    stats["mean_pre_order_leverage"] = fsum(leverage) / len(leverage) if leverage else None
    return stats


def comparison(paths, summaries, cfg):
    risk = common_risk(paths, cfg["danger"])
    n = risk["common_checks"]
    f, a = risk["fixed_danger_hours"], risk["adaptive_danger_hours"]
    fixed, adaptive = summaries["fixed"], summaries["adaptive"]
    difference = adaptive["final_usd"] - fixed["final_usd"]
    pp = 100 * difference / cfg["capital_usd"]
    criteria = dict(risk_ok=n > 0 and a < f,
                    liquidations_ok=adaptive["liquidations"] <= fixed["liquidations"],
                    return_ok=pp >= -cfg["return_tolerance_pp"])
    return dict(**risk, fixed_danger_pct=100*f/n if n else None,
                adaptive_danger_pct=100*a/n if n else None, delta_pp=pp, delta_usd=difference,
                **criteria, passed=all(criteria.values()))


def subperiods(paths, sigmas, cutoff, cfg):
    """Return quarterly slices and shared regime buckets without resetting positions."""
    initial = cfg["capital_usd"]
    times = [p.time for p in paths["fixed"]]
    groups = {f"Q{q}": [i for i,t in enumerate(times) if (t.month-1)//3+1 == q]
              for q in range(1, 5)}
    groups.update({label: [i for i,v in enumerate(sigmas) if (v > cutoff) == high]
                   for label, high in (("normal", False), ("high", True))})
    for group, indices in groups.items():
        if not indices:
            continue
        paired = {k: [paths[k][i] for i in indices] for k in ("fixed", "adaptive")}
        risk = common_risk(paired, cfg["danger"])
        for name, path in paths.items():
            quarterly = group.startswith("Q")
            if not quarterly and name not in paired:
                continue
            start = indices[0]
            base = path[start-1].balance if start else initial
            subset = [path[i] for i in indices]
            pnl = fsum(path[i].balance - (path[i-1].balance if i else initial) for i in indices)
            trading = name != "aave"
            live = [p.record for p in subset if p.record] if trading else []
            yield dict(group=group, strategy=name, hours=len(indices),
                       start_usd=base if quarterly else None, end_usd=subset[-1].balance if quarterly else None,
                       net_pnl_usd=pnl, return_pct=100*pnl/base if quarterly else None,
                       costs_usd=fsum(p.cost for p in subset),
                       funding_usd=fsum(r.funding_usd for r in live) if trading else None,
                       rebalances=sum(p.rebalanced for p in subset) if trading else None,
                       liquidations=sum(r.liquidation is not None for r in live) if trading else None,
                       common_checks=risk["common_checks"] if name in paired else None,
                       common_danger_hours=risk[name+"_danger_hours"] if name in paired else None,
                       min_buffer_pct=checks(subset, cfg["danger"])["min_buffer_pct"] if trading else None)
