"""Run with the same Python environment as test_stage3.py."""
import csv
import unittest
from dataclasses import replace
from datetime import datetime, timedelta
from math import log
from statistics import stdev

from hourly import HOUR, Hour
from position import Costs
from stage4 import DATA, END, START, calibration_inputs, common_risk
from strategies import (
    LendingCosts, Rules, compare, run_basis, run_lending, should_reduce, volatility,
)

FREE = Costs(0, 0, 0, 0)


def bar(i, op, close):
    return Hour(START + i * HOUR, op, op, op, op, op, max(op, close),
                close, close, close, None, None)


def lending_row():
    return dict(hour_open_utc=START.isoformat(), aave_asof_utc=(START - HOUR).isoformat(),
                aave_apy_percent="5", aave_update_utc="", aave_update_apy_percent="")


class SignalTests(unittest.TestCase):
    def test_windows_and_reference_std(self):
        closes = [100 + (i * 13) % 17 for i in range(400)]
        for days in (3, 7, 14):
            n = 24 * days
            result = volatility(closes, days)
            self.assertEqual(result[:n+1], [None] * (n + 1))
            for t in (n + 1, len(closes) - 1):
                expected = stdev(log(closes[i] / closes[i-1]) for i in range(t-n, t))
                self.assertAlmostEqual(result[t], expected, places=14)

    def test_future_and_unfinished_closes_invisible(self):
        prices = [100] * 240
        old = volatility(prices, 7)
        prices[200:] = [130] * 40
        changed = volatility(prices, 7)
        self.assertEqual(changed[:201], old[:201])
        self.assertEqual(old[201], 0)
        self.assertGreater(changed[201], 0)

    def test_boundary_and_illustrative_thresholds(self):
        rules = Rules(.005, .07)
        self.assertEqual(rules.adaptive(.005), .045)
        self.assertEqual(rules.adaptive(.005001), .07)
        self.assertTrue(should_reduce(.045, .045))
        self.assertFalse(should_reduce(.17, .15))
        self.assertTrue(should_reduce(.17, .18))
        self.assertFalse(should_reduce(.5, .045))
        self.assertFalse(should_reduce(.02, None))
        with self.assertRaises(ValueError):
            Rules(.005, .173)
        with self.assertRaises(ValueError):
            rules.adaptive(None)


class PolicyTests(unittest.TestCase):
    def test_same_open_and_first_divergence(self):
        bars = [bar(0, 10000, 11400), bar(1, 11400, 11600), bar(2, 11600, 11600)]
        hold, fixed, adaptive = [
            run_basis(bars, [threshold] * 3, 10000, .173, FREE)
            for threshold in (None, .045, .07)]
        for path in (fixed, adaptive):
            self.assertEqual(path[0].record.order, hold[0].record.order)
            self.assertEqual(path[1].record.before, hold[1].record.before)
        self.assertAlmostEqual(fixed[1].record.before.alpha, .05722)
        self.assertFalse(fixed[1].rebalanced)
        self.assertTrue(adaptive[1].rebalanced)
        self.assertAlmostEqual(adaptive[1].record.after_order.alpha, .173)
        self.assertTrue(fixed[2].rebalanced)
        self.assertAlmostEqual(fixed[2].record.after_order.alpha, .173)
        self.assertFalse(any(x.rebalanced for x in hold))
        self.assertEqual(hold[0].record.after_order.perp_btc, hold[2].record.before.perp_btc)
        self.assertEqual(hold[2].record.exit_trade.action, "close")

    def test_no_upper_rebalancing(self):
        bars = [bar(0, 10000, 8000), bar(1, 8000, 8000)]
        result = run_basis(bars, [.07, .07], 10000, .173, FREE)
        self.assertGreater(result[1].record.before.alpha, .173)
        self.assertFalse(result[1].record.requested)

    def test_liquidation_keeps_cash_and_stops_risk_checks(self):
        bars = [bar(0, 10000, 11600), replace(bar(1, 11600, 11600), mark_high=12500),
                bar(2, 11600, 12000), bar(3, 12000, 12500)]
        hold = run_basis(bars, [None] * 4, 10000, .173, FREE)
        fixed = run_basis(bars, [.045] * 4, 10000, .173, FREE)
        self.assertEqual(hold[1].record.liquidation.phase, "intrahour")
        self.assertIsNone(hold[2].record)
        self.assertEqual(hold[1].balance, hold[-1].balance)
        self.assertEqual(hold[-1].cost, 0)
        self.assertIsNotNone(fixed[-1].record)
        self.assertEqual(common_risk(dict(fixed=hold, adaptive=fixed))["common_checks"], 1)


class LendingTests(unittest.TestCase):
    def test_switch_mid_hour_and_fees(self):
        row = lending_row()
        row.update(aave_update_utc=(START + timedelta(minutes=15)).isoformat(),
                   aave_update_apy_percent="10")
        point, = run_lending([row], 10000, LendingCosts(3, 4))
        expected = 9997 * 1.05**(.25/8760) * 1.10**(.75/8760) - 4
        self.assertAlmostEqual(point.balance, expected, places=9)
        self.assertAlmostEqual(point.interest, expected - 9993, places=9)
        self.assertEqual(point.cost, 7)

    def test_reject_future_rate(self):
        row = lending_row()
        row["aave_asof_utc"] = (START + HOUR).isoformat()
        with self.assertRaises(ValueError):
            run_lending([row], 10000)

    def test_fees_only_once(self):
        first = lending_row()
        first["aave_apy_percent"] = "0"
        rows = [dict(first, hour_open_utc=(START + i * HOUR).isoformat()) for i in range(3)]
        path = run_lending(rows, 100, LendingCosts(3, 4))
        self.assertEqual([p.balance for p in path], [97, 97, 93])
        self.assertEqual([p.cost for p in path], [3, 0, 4])


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows, signals, cutoff = calibration_inputs()
        cls.cutoff = cutoff
        cls.signals = signals
        cls.paths = compare(rows, signals, Rules(cutoff, .07))

    def test_calendar_and_warmup(self):
        self.assertEqual(len(self.signals), 5448)
        self.assertIsNotNone(self.signals[0])
        for path in self.paths.values():
            self.assertEqual(len(path), 5448)
            self.assertEqual(path[0].time, START)
            self.assertEqual(path[-1].time + HOUR, END)
        for name in ("fixed", "hold"):
            self.assertEqual(self.paths[name][0].record.order, self.paths["adaptive"][0].record.order)

    def test_thresholds_and_actual_trade_decisions(self):
        for name in ("fixed", "adaptive"):
            for p, sigma in zip(self.paths[name], self.signals, strict=True):
                if p.record is None:
                    continue
                threshold = .07 if name == "adaptive" and sigma > self.cutoff else .045
                self.assertEqual(p.threshold, threshold)
                if p.record.before:
                    self.assertEqual(p.record.requested, p.record.before.alpha <= threshold)
                if p.rebalanced:
                    self.assertAlmostEqual(p.record.after_order.alpha, .173)
        self.assertTrue(any(p.rebalanced for p in self.paths["adaptive"]))
        self.assertFalse(any(p.rebalanced for p in self.paths["hold"]))

    def test_aave_vs_original_daily_observations(self):
        # Independent compounding on the original UTC timestamps, no hourly split.
        balance, left, apy = 10000, START, None
        with (DATA.parent / "aave_ethereum_usdc.csv").open(newline="", encoding="utf-8") as src:
            for row in csv.DictReader(src):
                t = datetime.fromisoformat(row["observation_utc"].replace("Z", "+00:00"))
                if t >= END:
                    break
                if t > START:
                    balance *= (1 + apy / 100) ** ((t - left).total_seconds() / 31536000)
                    left = t
                apy = float(row["base_apy_percent"])
        balance *= (1 + apy / 100) ** ((END - left).total_seconds() / 31536000)
        self.assertAlmostEqual(self.paths["aave"][-1].balance, balance, places=6)


if __name__ == "__main__":
    unittest.main()
