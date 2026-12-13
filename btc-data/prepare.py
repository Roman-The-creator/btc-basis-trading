"""Build the frozen BTC hourly dataset from local CSVs. Python 3.9+, stdlib."""
import csv
import math
from bisect import bisect_right
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
UTC = timezone.utc
HOUR = timedelta(hours=1)
START = datetime(2023, 12, 1, tzinfo=UTC)
END = datetime(2026, 1, 1, tzinfo=UTC)
HL_GAP = datetime(2024, 8, 15, 13, tzinfo=UTC)
# Half-open ranges. The August break is for price history only.
PERIODS = (
    ("warmup", START, datetime(2024, 1, 1, tzinfo=UTC)),
    ("calibration", datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 8, 15, tzinfo=UTC)),
    ("excluded", datetime(2024, 8, 15, tzinfo=UTC), datetime(2024, 9, 1, tzinfo=UTC)),
    ("validation", datetime(2024, 9, 1, tzinfo=UTC), datetime(2025, 1, 1, tzinfo=UTC)),
    ("test", datetime(2025, 1, 1, tzinfo=UTC), END),
)
SCORED = {"calibration", "validation", "test"}
PRIOR_CLOSES = 14 * 24 + 1


def read_series(filename, time_column):
    """Keep distinct event times. Only collapse exact duplicate observations."""
    records = {}
    duplicates = 0
    with (ROOT / filename).open(encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src):
            stamp = datetime.fromisoformat(row.pop(time_column).replace("Z", "+00:00"))
            if stamp.tzinfo is None:
                raise ValueError(f"{filename}: timezone missing at {stamp}")
            stamp = stamp.astimezone(UTC)
            if not START <= stamp < END:
                raise ValueError(f"{filename}: unexpected date {stamp}")
            if not all(math.isfinite(float(value)) for value in row.values()):
                raise ValueError(f"{filename}: non-finite value at {stamp}")
            if stamp in records:
                if records[stamp] != row:
                    raise ValueError(f"{filename}: conflicting data at {stamp}")
                duplicates += 1
            records[stamp] = row
    print(filename, len(records), "duplicates removed:", duplicates)
    return records


def by_hour(records):
    events = {}
    for stamp, record in records.items():
        hour = stamp.replace(minute=0, second=0, microsecond=0)
        if hour in events:
            raise ValueError(f"Multiple observations in {hour}")
        events[hour] = (stamp.isoformat(), record["rate"])
    return events


def check_calendar(label, actual, expected):
    actual = set(actual)
    if actual != expected:
        raise ValueError(f"{label}: missing {sorted(expected - actual)[:3]}, "
                         f"unexpected {sorted(actual - expected)[:3]}")


def build():
    prices = read_series("btc_hourly.csv", "hour_open_utc")
    hl = by_hour(read_series("hyperliquid_funding.csv", "event_utc"))
    bn_raw = read_series("binance_funding.csv", "event_utc")
    if any(int(row["interval_hours"]) != 8 for row in bn_raw.values()):
        raise ValueError("Check Binance funding schedule")
    bn = by_hour(bn_raw)
    aave = read_series("aave_ethereum_usdc.csv", "observation_utc")
    snapshots = sorted(aave)
    hours = {START + i * HOUR for i in range((END - START) // HOUR)}
    check_calendar("BTC", prices, hours)
    check_calendar("Hyperliquid", hl, hours - {HL_GAP})
    check_calendar("Binance", bn, {h for h in hours if h.hour % 8 == 0})
    check_calendar("Aave", (t.date() for t in snapshots), {h.date() for h in hours})
    if len(snapshots) != (END - START).days or any(
        float(row["base_apy_percent"]) <= -100 for row in aave.values()
    ):
        raise ValueError("Invalid daily Aave series")

    rows = []
    for period, left, right in PERIODS:
        if left != START + len(rows) * HOUR or left >= right:
            raise ValueError(f"Invalid split at {period}")
        if period in SCORED and left - PRIOR_CLOSES * HOUR < START:
            raise ValueError(f"Insufficient price history for {period}")
        for i in range((right - left) // HOUR):
            t = left + i * HOUR
            candle = prices[t]
            for leg in ("spot", "mark", "perp_trade"):
                op, hi, lo, cl = (float(candle[f"{leg}_{field}"])
                                  for field in ("open", "high", "low", "close"))
                if not 0 < lo <= min(op, cl) <= max(op, cl) <= hi:
                    raise ValueError(f"Invalid {leg} OHLC at {t}")
            prev = prices.get(t - HOUR, {})
            # Only snapshots already available at t. Keep exact intrahour updates
            # separately for time-weighted Aave accrual through the final hour.
            j = bisect_right(snapshots, t)
            last = snapshots[j - 1] if j else None
            update = snapshots[j] if j < len(snapshots) and snapshots[j] < t + HOUR else None
            if period in SCORED and (t not in hl or last is None or not prev):
                raise ValueError(f"Incomplete inputs at {t}")
            hl_time, hl_rate = hl.get(t, ("", ""))
            bn_time, bn_rate = bn.get(t, ("", ""))
            rows.append({
                "hour_open_utc": t.isoformat(), "period": period,
                "prev_spot_close": prev.get("spot_close", ""),
                "prev_mark_close": prev.get("mark_close", ""),
                **candle,
                "hl_status": "event" if t in hl else "missing",
                "hl_event_utc": hl_time, "hl_rate": hl_rate,
                "binance_status": "event" if t in bn else "not_scheduled",
                "binance_event_utc": bn_time, "binance_rate": bn_rate,
                "aave_asof_utc": last.isoformat() if last else "",
                "aave_apy_percent": aave[last]["base_apy_percent"] if last else "",
                "aave_update_utc": update.isoformat() if update else "",
                "aave_update_apy_percent": aave[update]["base_apy_percent"] if update else "",
            })
    if len(rows) != len(hours):
        raise ValueError("Incomplete period coverage")
    return rows


if __name__ == "__main__":
    data = build()
    out = ROOT / "btc_backtest_hourly.csv"
    with out.open("w", newline="", encoding="utf-8") as dst:
        writer = csv.DictWriter(dst, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)
    print("Hours:", dict(Counter(r["period"] for r in data)))
    for key in ("hl_status", "binance_status"):
        print(key, dict(Counter(r[key] for r in data)))
    print("Missing HL:", [r["hour_open_utc"] for r in data if r["hl_status"] == "missing"])
