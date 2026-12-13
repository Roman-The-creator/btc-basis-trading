"""Rebuild the study from the four archived data sources. Run from any directory."""
from pathlib import Path
import subprocess
import sys
import os
import hashlib

root = Path(__file__).resolve().parent
os.chdir(root)
os.environ["PYTHONUTF8"] = "1"

def run(*args):
    print(">", *args, flush=True)
    subprocess.run([sys.executable, "-B", *args], check=True)

def verify(inputs):
    for line in Path('checksums.txt').read_text(encoding="utf-8").splitlines():
        expected, file = line.split('  ',1)
        if ('btc-data/' in file and not file.endswith('backtest_hourly.csv')) != inputs:
            continue
        data = Path(file).read_bytes()
        if file.endswith('.json'):
            data = data.replace(b'\r\n', b'\n')
        if hashlib.sha256(data).hexdigest()!=expected:
            raise ValueError(f'Checksum mismatch: {file}')
    print("Input checks passed." if inputs else "All backtest files match the reference checksums.", flush=True)

if __name__ == "__main__":
    inputs = [line.split("  ",1)[1] for line in Path("checksums.txt").read_text().splitlines() if "btc-data/" in line and "backtest_hourly" not in line]
    if not all((root / p).is_file() for p in inputs):
        if any((root / p).exists() for p in inputs):
            raise SystemExit("Incomplete input data. Restore all four CSVs or run btc-data/fetch.py.")
        run("btc-data/fetch.py")
    verify(True)
    run("btc-data/prepare.py")
    for step in ("stage5", "stage6"):
        run(f"btc-strategy/{step}.py")
    run("-m","unittest","discover","-s","btc-strategy","-p","test_stage*.py","-v")
    verify(False)
    run("plots.py")
