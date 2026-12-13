"""Fetch the project's public market observations. Python 3.9+, requests."""
import csv
import io
import hashlib
import zipfile
from pathlib import Path
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


OUT = Path(__file__).resolve().parent
UTC = timezone.utc
START = datetime(2023, 12, 1, tzinfo=UTC)
END = datetime(2026, 1, 1, tzinfo=UTC)
POOL = "aa70268e-4b52-42bf-a116-608b370f9501"
ARCHIVE = "https://data.binance.vision/data/"
STREAMS = {
    "spot": "spot/monthly/klines/BTCUSDT/1h/BTCUSDT-1h",
    "mark": "futures/um/monthly/markPriceKlines/BTCUSDT/1h/BTCUSDT-1h",
    "perp_trade": "futures/um/monthly/klines/BTCUSDT/1h/BTCUSDT-1h",
    "binance_funding": "futures/um/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate",
}


def session():
    s = requests.Session()
    retry = Retry(total=3, backoff_factor=1, allowed_methods={"GET", "POST"},
                  status_forcelist=[429, 500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


def iso(ms):
    return datetime.fromtimestamp(ms / 1000, UTC).isoformat()


def save(name, columns, rows):
    path = OUT / name
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)
    print(name, len(rows), flush=True)


def archive(job):
    stream, month = job
    url = ARCHIVE + STREAMS[stream] + "-" + month + ".zip"
    with session() as s:
        resp = s.get(url, timeout=35)
        resp.raise_for_status()
        checksum = s.get(url + ".CHECKSUM", timeout=35)
        checksum.raise_for_status()
    if hashlib.sha256(resp.content).hexdigest() != checksum.text.split()[0]:
        raise ValueError("Checksum mismatch " + url)
    with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
        rows = list(csv.reader(io.StringIO(z.read(z.namelist()[0]).decode("utf-8-sig"))))
    if not rows[0][0].isdigit():
        rows = rows[1:]
    records = []
    for row in rows:
        stamp = int(row[0])
        ms = stamp // 1000 if stamp >= 10**15 else stamp
        fields = row[1:3] if stream == "binance_funding" else row[1:5]
        records.append((ms, fields))
    return stream, records


def fetch_prices():
    months = [(START + timedelta(days=i)).strftime("%Y-%m")
              for i in range((END - START).days) if (START + timedelta(days=i)).day == 1]
    jobs = [(s, m) for m in months for s in STREAMS]
    tables = {s: {} for s in STREAMS}
    with ThreadPoolExecutor(5) as workers:
        for stream, records in workers.map(archive, jobs):
            for ms, fields in records:
                if ms in tables[stream]:
                    raise ValueError(f"Duplicate {stream} {ms}")
                tables[stream][ms] = fields
    hours = range(int(START.timestamp()*1000), int(END.timestamp()*1000), 3600000)
    streams = ["spot", "mark", "perp_trade"]
    for stream in streams:
        if set(tables[stream]) != set(hours):
            raise ValueError(f"Non-contiguous hours for {stream}")
    cols = [f"{s}_{field}" for s in streams for field in ("open", "high", "low", "close")]
    save("btc_hourly.csv", ["hour_open_utc"] + cols,
         [[iso(ms)] + sum((tables[s][ms] for s in streams), []) for ms in hours])
    save("binance_funding.csv", ["event_utc", "interval_hours", "rate"],
         [[iso(ms)] + fields for ms, fields in sorted(tables["binance_funding"].items())])


def fetch_aave():
    with session() as s:
        res = s.get("https://yields.llama.fi/chart/" + POOL, timeout=35)
        res.raise_for_status()
    rows = [[p["timestamp"], p["apyBase"]] for p in res.json()["data"]
            if START.date().isoformat() <= p["timestamp"][:10] < END.date().isoformat()
            and p.get("apyBase") is not None]
    save("aave_ethereum_usdc.csv", ["observation_utc", "base_apy_percent"], sorted(rows))


def fetch_hyperliquid():
    start = int(START.timestamp()*1000)
    end = int(END.timestamp()*1000)
    events = {}
    with session() as s:
        # Request less than a full page and keep the original settlement timestamps.
        for left in range(start, end, 14*86400000):
            right = min(left + 14*86400000, end) - 1
            res = s.post("https://api.hyperliquid.xyz/info", timeout=35,
                         json={"type":"fundingHistory", "coin":"BTC",
                               "startTime":left, "endTime":right})
            res.raise_for_status()
            for p in res.json():
                if left <= p["time"] <= right:
                    if p["time"] in events:
                        raise ValueError("Duplicate Hyperliquid settlement")
                    events[p["time"]] = p["fundingRate"]
    save("hyperliquid_funding.csv", ["event_utc", "rate"],
         [[iso(ms), rate] for ms, rate in sorted(events.items())])


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as workers:
        for task in [workers.submit(f) for f in (fetch_prices, fetch_aave, fetch_hyperliquid)]:
            task.result()
