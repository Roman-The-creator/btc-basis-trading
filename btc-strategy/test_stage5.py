"""Protocol invariants and independent checks of the frozen calibration artifacts."""
import csv
import json
import unittest
from itertools import product
from math import log
from statistics import stdev

from stage5 import (
    ROOT, LOWER, RAISED, WINDOWS, PERIODS, CONTROL, HOUR,
    compare_pair, fit, liquidation_bound, read_inputs, select, signals,
)


def score(common=100, fixed_danger=1, adaptive_danger=0, dollars=10000., liquidations=0):
    return compare_pair(
        dict(common_checks=common, fixed_danger_hours=fixed_danger,
             adaptive_danger_hours=adaptive_danger),
        dict(final_usd=10000., liquidations=0),
        dict(final_usd=dollars, liquidations=liquidations),
    )


class SelectionTests(unittest.TestCase):
    def test_strict_risk_non_strict_net_and_liquidations(self):
        self.assertTrue(score()["passed"])
        self.assertFalse(score(fixed_danger=0, dollars=10001.)["passed"])
        self.assertFalse(score(common=0, fixed_danger=0)["passed"])
        self.assertFalse(score(dollars=9999.999999)["passed"])
        self.assertFalse(score(liquidations=1)["passed"])

    def test_intersection_and_no_fallback_winner(self):
        ok = dict(days=7, raised=.07, **score())
        fail = dict(ok, passed=False)
        self.assertIsNone(select([ok], [fail]))
        self.assertIsNone(select([fail], [ok]))
        self.assertEqual(select([ok], [ok]), CONTROL)

    def test_selection_uses_shares_then_predeclared_ties(self):
        first = dict(days=14, raised=.07, **score(200, 3, 2))
        second = dict(days=7, raised=.06, **score(50, 2, 1))
        rows = [first, second]
        self.assertEqual(select(rows, rows), (14, .07))
        rows.extend([dict(first, days=3), dict(first, days=7, raised=.05)])
        self.assertEqual(select(rows, rows), (7, .05))
        rows.append(dict(first, days=3, raised=.05))
        self.assertEqual(select(rows, rows[::-1]), (3, .05))


class FrozenResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups, cls.digest = read_inputs()
        cls.series, cls.cutoffs = fit(cls.groups["warmup"], cls.groups["calibration"])
        cls.config = json.loads((ROOT / "stage5_frozen.json").read_text(encoding="utf-8"))
        with (ROOT / "stage5_candidates.csv").open(newline="", encoding="utf-8") as f:
            cls.table = list(csv.DictReader(f))

    def test_periods_and_liquidation_order(self):
        self.assertEqual(self.digest, self.config["input_rows_through_2024_sha256"])
        for name, (start, end) in PERIODS.items():
            rows = self.groups[name]
            self.assertEqual(len(rows), (end - start) // HOUR)
            self.assertLess(liquidation_bound(rows), LOWER)
        risky = dict(prev_spot_close=1, prev_mark_close=1, spot_low=.1, mark_high=1)
        with self.assertRaises(ValueError):
            liquidation_bound([risky])

    def test_percentiles_and_first_validation_signals(self):
        for d in WINDOWS:
            ordered = sorted(self.series[d])
            x = (len(ordered) - 1) * .75
            j = int(x)
            expected = ordered[j] + (ordered[j+1] - ordered[j]) * (x - j)
            self.assertAlmostEqual(expected, self.cutoffs[d], places=15)
            self.assertEqual(self.config["signal"]["cutoffs_by_days"][str(d)], self.cutoffs[d])
            validation = signals(self.groups["excluded"], self.groups["validation"], d)
            closes = [float(r["mark_close"]) for r in self.groups["excluded"][-24*d-1:]]
            self.assertAlmostEqual(validation[0], stdev(log(b/a) for a,b in zip(closes, closes[1:])))
            for row in self.table:
                if int(row["days"]) != d:
                    continue
                self.assertEqual(float(row["cutoff_hourly"]), self.cutoffs[d])
                series = validation if row["period"] == "validation" else self.series[d]
                self.assertEqual(int(row["high_vol_hours"]), sum(v > expected for v in series))

    def test_all_30_results_and_frozen_status(self):
        self.assertEqual(len(self.table), 30)
        keys = {(r["period"], int(r["days"]), float(r["raised"])) for r in self.table}
        self.assertEqual(keys, set(product(PERIODS, WINDOWS, RAISED)))
        passed = {name: set() for name in PERIODS}
        for row in self.table:
            valid = (int(row["common_checks"]) > 0
                     and int(row["adaptive_danger_hours"]) < int(row["fixed_danger_hours"])
                     and int(row["liquidations"]) <= int(row["fixed_liquidations"])
                     and float(row["net_pnl_usd"]) >= float(row["fixed_net_pnl_usd"]))
            self.assertEqual(row["passed"], str(valid))
            if valid:
                passed[row["period"]].add((int(row["days"]), float(row["raised"])))
            self.assertLessEqual(float(row["rebalance_turnover_usd"]), float(row["turnover_usd"]))
        for name, winners in passed.items():
            saved = self.config["periods"][name]["passed"]
            self.assertEqual(winners, {(p["days"], p["raised"]) for p in saved})
        self.assertEqual(len(passed["calibration"]), 5)
        self.assertFalse(passed["validation"])
        self.assertIsNone(self.config["selected"])
        self.assertEqual(self.config["status"], "no_eligible_candidate")
        self.assertFalse(self.config["signal"]["refit"])


if __name__ == "__main__":
    unittest.main()
