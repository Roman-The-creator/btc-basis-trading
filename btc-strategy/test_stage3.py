import csv
import unittest
from dataclasses import replace
from datetime import datetime, timezone, timedelta
from itertools import islice
from pathlib import Path

from demo import calibration_day
from hourly import Episode, Hour, HOUR
from position import Costs, Position

FREE = Costs(0, 0, 0, 0)
T = datetime(2024, 1, 1, tzinfo=timezone.utc)
DATA = Path(__file__).resolve().parent.parent / "btc-data" / "btc_backtest_hourly.csv"


def flat(i=0, price=10000, rate=0.0):
    t = T + i * HOUR
    return Hour(t, *([price] * 9), t, rate)


def example(costs=FREE):
    p = Position(100, 0.25, costs)
    p.open(10000, 10000, 10000)
    return p


class Accounting(unittest.TestCase):
    def test_open_and_reprice(self):
        p = example()
        self.assertAlmostEqual(p.state().spot_btc, 0.0075)
        self.assertAlmostEqual(p.state().perp_btc, -0.0075)
        self.assertEqual(p.state().total, 100)
        self.assertEqual(p.state().equity, 25)
        self.assertAlmostEqual(p.state().maintenance, 0.9375)
        self.assertAlmostEqual(p.state().liq_price, 10000 / (0.75 * 1.0125))
        p.mark(11000, 11000)
        s = p.state()
        self.assertEqual((s.spot_usd, s.equity, s.total), (82.5, 17.5, 100))
        self.assertAlmostEqual(s.alpha, 0.175)
        p.mark(11000, 11100)
        self.assertAlmostEqual(p.state().total, 99.25)

    def test_funding_signed_once(self):
        p = example()
        self.assertAlmostEqual(p.settle(T, .0001), .0075)
        self.assertAlmostEqual(p.hedge.balance, 25.0075)
        with self.assertRaises(ValueError):
            p.settle(T, .0001)
        p.mark(10000, 10000)
        self.assertAlmostEqual(p.hedge.balance, 25.0075)
        self.assertAlmostEqual(p.settle(T + HOUR, -.0001), -.0075)
        self.assertAlmostEqual(p.hedge.balance, 25)

    def test_manual_rebalance(self):
        p = example()
        p.mark(11600, 11600)
        self.assertEqual((p.spot.balance, p.hedge.balance), (87, 13))
        trade = p.reduce(11600)
        self.assertAlmostEqual(trade.transfer, 12)
        self.assertAlmostEqual(trade.btc, 12 / 11600)
        self.assertAlmostEqual(p.state().spot_btc, 75 / 11600)
        self.assertAlmostEqual(p.state().perp_btc, -75 / 11600)
        self.assertAlmostEqual(p.hedge.balance, 25)
        self.assertAlmostEqual(p.state().total, 100)
        self.assertIsNone(p.reduce(11600))

    def test_costs_all_orders(self):
        c = Costs(.001, .002, .003, .004, .1)
        p = Position(100, .25, c)
        entry = p.open(10000, 10000, 10000)
        q = entry.btc
        self.assertAlmostEqual(entry.spot_fill, 10030)
        self.assertAlmostEqual(entry.perp_fill, 9960)
        expected = q * (10030 / .999 - 10000 + 40 + 9960 * .002) + .1
        self.assertAlmostEqual(100 - p.state().total, expected)
        self.assertAlmostEqual(p.state().alpha, .25)
        p.mark(11600, 11600)
        for action in (p.reduce, p.close):
            before = p.state().total
            trade = action(11600)
            self.assertAlmostEqual(trade.spot_fill, 11600 * .997)
            self.assertAlmostEqual(trade.perp_fill, 11600 * 1.004)
            loss = trade.btc * 11600 * (1.004 * 1.002 - .997 * .999) + .1
            self.assertAlmostEqual(before - p.state().total, loss)
            self.assertAlmostEqual(trade.cost, loss)
            if trade.action == "reduce":
                self.assertAlmostEqual(p.state().alpha, .25)
        self.assertEqual((p.state().spot_btc, p.state().perp_btc), (0, 0))

    def test_execution_differs_from_mark(self):
        p = Position(100, .25, FREE)
        entry = p.open(10000, 10020, 10030)
        self.assertAlmostEqual(p.state().total, 100 + 10 * entry.btc)
        p.mark(11600, 11610)
        before = p.state().total
        trade = p.reduce(11630)
        self.assertAlmostEqual(p.state().total, before - 20 * trade.btc)
        self.assertAlmostEqual(p.state().alpha, .25)
        self.assertEqual(p.hedge.global_state.mark_price, 11610)
        self.assertEqual(p.hedge.internal_state.positions[0].entry_price, 10030)

    def test_exact_barrier(self):
        p = example()
        p.check_high(p.state().liq_price)
        self.assertEqual(p.status, "liquidated")
        self.assertAlmostEqual(p.liquidation.equity_before_wipe, p.liquidation.maintenance)

    def test_initial_leverage_and_tier(self):
        for capital, target in [(100, .01), (250_000_000, .25)]:
            p = Position(capital, target, FREE)
            with self.assertRaises(ValueError):
                p.open(10000, 10000, 10000)
            self.assertEqual(p.state().total, capital)


class Sequencing(unittest.TestCase):
    def test_funding_then_decision_then_reduction_then_high(self):
        e = Episode(Position(100, .25, FREE))
        first = replace(flat(rate=.001), spot_close=11600, mark_close=11600, mark_high=11600)
        initial = e.step(first)
        self.assertEqual(initial.funding_usd, 0)
        # 14k breaches the old barrier (~13.17k) but not the new one (~15.28k).
        bar = replace(flat(1, 11600, .0001), mark_high=14000)
        r = e.step(bar, lambda s: s.alpha <= .14)
        self.assertAlmostEqual(r.funding_usd, .0087)
        self.assertAlmostEqual(r.before.equity, 13.0087)
        self.assertAlmostEqual(r.order.transfer, .25 * 100.0087 - 13.0087)
        self.assertAlmostEqual(r.after_order.alpha, .25)
        self.assertIsNone(r.liquidation)
        self.assertAlmostEqual(r.end.total, 100.0087)
        with self.assertRaises(ValueError):
            e.step(bar)

    def test_high_breached_then_recovered(self):
        e = Episode(Position(100, .25, Costs(gas=.05)))
        first = e.step(flat())
        r = e.step(replace(flat(1), mark_high=14000))
        self.assertEqual(r.liquidation.phase, "intrahour")
        self.assertEqual(r.exit_trade.action, "liquidation_exit")
        self.assertEqual(r.exit_trade.perp_fee, 0)
        self.assertAlmostEqual(r.end.total, first.end.spot_btc * 10000 * .9995**2 - .05)
        self.assertEqual((r.end.spot_btc, r.end.perp_btc, r.end.equity), (0, 0, 0))
        with self.assertRaises(ValueError):
            e.step(flat(2))

    def test_late_funding_does_not_change_opening_decision(self):
        def replay(rate):
            e = Episode(Position(100, .25, FREE))
            e.step(replace(flat(), spot_close=11600, mark_close=11600, mark_high=11600))
            bar = replace(flat(1, 11600, rate), event=T + HOUR + timedelta(minutes=14),
                          mark_open=11610, perp_open=11620, mark_high=11650)
            return e.step(bar, lambda s: s.alpha <= .13)
        plus, minus = replay(.001), replay(-.001)
        self.assertEqual(plus.before, minus.before)
        self.assertEqual(plus.order, minus.order)
        self.assertEqual(plus.order.action, "reduce")
        self.assertAlmostEqual(plus.funding_short_btc, -plus.after_order.perp_btc)
        self.assertAlmostEqual(plus.funding_usd, plus.funding_short_btc * 11600 * .001)
        self.assertAlmostEqual(plus.end.total - minus.end.total, 2 * plus.funding_usd)

    def test_no_scheduled_funding_and_missing_hour(self):
        e = Episode(Position(100, .25, FREE))
        e.step(flat())
        with self.assertRaises(ValueError):
            e.step(flat(2))
        r = e.step(replace(flat(1), event=None, rate=None))
        self.assertEqual(r.funding_usd, 0)
        self.assertEqual(r.end.total, 100)

    def test_gap_cancels_order(self):
        e = Episode(Position(100, .25, FREE))
        e.step(flat())
        r = e.step(replace(flat(1), mark_open=14000, mark_high=14000), lambda s: True)
        self.assertTrue(r.requested)
        self.assertIsNone(r.order)
        self.assertEqual(r.liquidation.phase, "gap")

    def test_funding_can_trigger_liquidation(self):
        e = Episode(Position(100, .25, FREE))
        e.step(replace(flat(), mark_close=13168, mark_high=13168))
        r = e.step(replace(flat(1, rate=-.001), prev_mark=13168), lambda s: self.fail())
        self.assertEqual(r.liquidation.phase, "funding")
        self.assertIsNone(r.before)
        self.assertAlmostEqual(r.funding_usd, -.09876)

    def test_csv_prior_close_and_terminal_sale(self):
        with DATA.open(encoding="utf-8", newline="") as src:
            rows = (r for r in csv.DictReader(src) if r["period"] == "calibration")
            one, two = next(rows), next(rows)
        e = Episode(Position(10000))
        first = e.step(Hour.from_row(one))
        self.assertAlmostEqual(first.funding_usd, -first.after_order.perp_btc * 42310 * .0000617991)
        r = e.step(Hour.from_row(two), final=True)
        self.assertAlmostEqual(r.funding_usd, -first.end.perp_btc * 42503.5 * .0000400063)
        self.assertEqual(r.exit_trade.action, "close")
        self.assertIsNone(Hour.from_row(two, "binance").event)
        with self.assertRaises(ValueError):
            Hour.from_row({**two, "hl_status": "missing", "hl_rate": "", "hl_event_utc": ""})

    def test_day_reconciles_directly_to_raw_quotes(self):
        # Independent cash flow calculation. No use of Trade.cost or library P&L.
        with DATA.open(encoding="utf-8", newline="") as src:
            rows = list(islice((r for r in csv.DictReader(src)
                                if r["period"] == "calibration"), 24))
        records = calibration_day()
        q = records[0].after_order.spot_btc
        rate = .0005
        spot_buy = float(rows[0]["spot_open"]) * (1 + rate) / (1 - rate)
        spot_sell = float(rows[-1]["spot_close"]) * (1 - rate)**2
        perp_sell = float(rows[0]["perp_trade_open"]) * (1 - rate)**2
        perp_buy = float(rows[-1]["perp_trade_close"]) * (1 + rate)**2
        funding = sum(q * float(r["prev_mark_close"]) * float(r["hl_rate"]) for r in rows)
        self.assertAlmostEqual(sum(r.funding_usd for r in records), funding)
        expected = 10000 + q * (spot_sell - spot_buy + perp_sell - perp_buy) + funding
        self.assertAlmostEqual(records[-1].end.total, expected)


if __name__ == "__main__":
    unittest.main()
