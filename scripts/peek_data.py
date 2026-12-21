"""Show a few lines of every dataset CSV under a data directory."""

import csv
import glob
import os
import sys

data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 3

files = sorted(glob.glob(os.path.join(data_dir, "*", "*.csv")))
if not files:
    sys.exit(f"no CSV files under {data_dir}/*/*.csv (run scripts/download.py first)")

for path in files:
    size_mb = os.path.getsize(path) / 1e6
    print(f"\n=== {os.path.relpath(path, data_dir)} ({size_mb:.1f} MB)")
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        print("  header:", header)
        for i, row in enumerate(r):
            if i >= n:
                break
            cells = [c if len(c) <= 120 else c[:120] + "...]" for c in row]
            print(f"  {i}: {cells}")
