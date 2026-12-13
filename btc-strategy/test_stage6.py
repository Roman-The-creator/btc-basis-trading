"""Cross-check the exported 2025 results, including the independent cash ledger."""
import csv
import json
import unittest
from datetime import datetime
from math import fsum, prod, log
from statistics import stdev

from stage6 import OUT, load, HOUR


def read(name):
    with (OUT / name).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


class AnnualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg, cls.groups, cls.source, cls.start, cls.end = load()
        cls.rows = read("hourly.csv")
        cls.report = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
        cls.results = cls.report["results"]
        cls.trades = read("trades.csv")
        cls.capital = cls.cfg["capital_usd"]

    def test_calendar_cutoff_and_decisions(self):
        self.assertEqual(self.cfg["status"], "no_eligible_candidate")
        self.assertEqual(self.report["descriptive_only"], self.cfg["descriptive_only"])
        self.assertEqual(len(self.rows), 8760)
        control = self.cfg["descriptive_only"]
        n = 24 * control["days"]
        prices = [float(r["mark_close"]) for r in self.groups["validation"][-n-1:]]
        for i, (row, raw) in enumerate(zip(self.rows, self.source, strict=True)):
            self.assertEqual(datetime.fromisoformat(row["hour_open_utc"]), self.start + i * HOUR)
            sigma = float(row["sigma_hourly"])
            if i % 71 == 0:
                reference = stdev(log(b/a) for a,b in zip(prices[-n-1:], prices[-n:]))
                self.assertAlmostEqual(sigma, reference, places=14)
            prices.append(float(raw["mark_close"]))
            high = sigma > control["cutoff_hourly"]
            self.assertEqual(int(row["high_vol"]), int(high))
            for k in ("fixed", "adaptive"):
                level = control["raised"] if high and k == "adaptive" else self.cfg["lower"]
                self.assertEqual(float(row[k+"_threshold"]), level)
                if i:
                    self.assertEqual(int(row[k+"_requested"]), float(row[k+"_alpha_before"]) <= level)

    def test_direct_settlements_at_traded_fills(self):
        # Use actual fills and fees, not the accounting decomposition in summary.json.
        for k in ("hold", "fixed", "adaptive"):
            balance = self.capital
            trades = [r for r in self.trades if r["strategy"] == k and r["scenario"] == "base"]
            for tr in trades:
                qty = float(tr["btc"])
                sign = 1 if tr["action"] == "open" else -1
                balance -= sign * qty * float(tr["spot_fill"])
                if tr["perp_fill"]:
                    balance += sign * qty * float(tr["perp_fill"])
                else:
                    balance -= abs(float(tr["forced_short_btc"])) * float(tr["trigger_mark"])
                    balance -= float(tr["equity_before_wipe"])
                balance -= sum(float(tr[field]) for field in ("spot_fee", "perp_fee", "gas"))
            total = 0.
            for row, raw in zip(self.rows, self.source, strict=True):
                due = float(row[k+"_funding_short_btc"]) * float(raw["prev_mark_close"]) * float(raw["hl_rate"])
                self.assertAlmostEqual(due, float(row[k+"_funding_usd"]), places=9)
                total += due
            self.assertAlmostEqual(balance + total, self.results[k]["final_usd"], places=7)
            self.assertAlmostEqual(total, self.results[k]["funding_usd"], places=7)

    def test_annual_and_quarterly_balance(self):
        periods = read("periods.csv")
        for k, item in self.results.items():
            qs = [p for p in periods if p["strategy"] == k and p["group"].startswith("Q")]
            self.assertEqual(len(qs), 4)
            self.assertEqual(sum(int(p["hours"]) for p in qs), 8760)
            self.assertAlmostEqual(fsum(float(p["net_pnl_usd"]) for p in qs), item["net_pnl_usd"])
            ratio = prod(1 + float(p["return_pct"])/100 for p in qs)
            self.assertAlmostEqual(100*(ratio-1), item["annualized_pct"])
            self.assertAlmostEqual(item["return_pct"], item["annualized_pct"])
            self.assertEqual(float(self.rows[-1][k+"_end_usd"]), item["final_usd"])
            self.assertAlmostEqual(fsum(float(row[k+"_cost_usd"]) for row in self.rows), item["costs_usd"])
            peak, dd = self.capital, 0.
            for r in self.rows:
                value = float(r[k+"_end_usd"])
                peak = max(peak, value)
                dd = max(dd, (peak-value)/peak)
            self.assertAlmostEqual(-100*dd, item["max_drawdown_pct"])
        self.assertLess(self.results["aave"]["final_error_usd"], 1e-6)

    def test_regimes_and_danger(self):
        periods = read("periods.csv")
        for k in ("fixed", "adaptive"):
            regimes = [r for r in periods if r["group"] in ("normal", "high") and r["strategy"] == k]
            self.assertEqual(sum(int(r["hours"]) for r in regimes), 8760)
            self.assertAlmostEqual(sum(float(r["net_pnl_usd"]) for r in regimes), self.results[k]["net_pnl_usd"])
            common = [r for r in self.rows if r["fixed_buffer_before"] and r["adaptive_buffer_before"]]
            self.assertEqual(len(common), self.report["comparison"]["common_checks"])
            n = sum(float(r[k+"_buffer_before"]) <= self.cfg["danger"] for r in common)
            self.assertEqual(n, self.report["comparison"][k+"_danger_hours"])
            self.assertEqual(n, sum(int(r["common_danger_hours"]) for r in regimes))

    def test_liquidation_between_checks_and_cash_after(self):
        row, = [r for r in self.rows if r["hold_liquidation"]]
        trade, = [t for t in self.trades if t["action"] == "liquidation_exit" and t["scenario"] == "base"]
        self.assertEqual(row["hour_open_utc"], trade["hour_open_utc"])
        self.assertGreater(float(row["hold_buffer_before"]), self.cfg["danger"])
        self.assertGreaterEqual(float(row["mark_high"]), float(trade["trigger_mark"]))
        for r in self.rows[self.rows.index(row)+1:]:
            self.assertEqual(r["hold_end_usd"], row["hold_end_usd"])
            self.assertFalse(r["hold_buffer_before"])
            self.assertEqual(float(r["hold_funding_usd"]), 0)

    def test_scenarios_and_example(self):
        scenarios = read("scenarios.csv")
        self.assertEqual({s["scenario"] for s in scenarios},
                         {"base", "3d", "14d", "double_cost", "binance_funding"})
        for s in scenarios:
            self.assertEqual(float(s["cutoff_hourly"]), self.cfg["signal"]["cutoffs_by_days"][s["days"]])
            self.assertAlmostEqual(float(s["delta_pp"]), float(s["adaptive_return_pct"])-float(s["fixed_return_pct"]))
            self.assertEqual(s["passed"], "False")
        episode = read("episode.csv")
        first = next(r for r in self.rows if r["adaptive_requested"] != r["fixed_requested"])
        self.assertEqual(self.report["example_source"], "test")
        self.assertEqual(self.report["example_hour"], first["hour_open_utc"])
        self.assertEqual({r["hour_open_utc"] for r in episode if r["offset_hours"] == "0"},
                         {first["hour_open_utc"]})


if __name__ == "__main__":
    unittest.main()
