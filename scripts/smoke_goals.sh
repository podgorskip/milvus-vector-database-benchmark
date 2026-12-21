#!/usr/bin/env bash

# Runs every query once on the dataset in $DATASET (db already loaded) and prints exit code and output.
# Usage: DATASET=cohere-small-100k scripts/smoke_goals.sh
# Test vectors are taken from the dataset's test.csv (first 2 rows) and written to results/smoke-*.txt.

cd "$(dirname "$0")/.."
DS=${DATASET:-cohere-small-100k}
RADIUS=$(python3 -c "import sys; sys.path.insert(0,'scripts'); import config; print(config.get_dataset('$DS').radius)")
HALF=$(python3 -c "print($RADIUS/2)")
mkdir -p results
python3 - "$DS" <<'PY'
import csv, sys
rows = []
with open(f"data/{sys.argv[1]}/test.csv", newline="") as f:
    r = csv.reader(f); next(r)
    for _, v in zip(range(2), r):
        rows.append(v[1].strip("[]"))
open("results/smoke-one.txt", "w").write(rows[0] + "\n")
open("results/smoke-two.txt", "w").write("\n".join(rows) + "\n")
PY
run() { echo "\$ db $*"; docker compose run --rm -T benchmark db "$@" 2>/dev/null | head -${LINES_MAX:-3} | cut -c1-110; echo "exit=${PIPESTATUS[0]}"; }
ONE=/results/smoke-one.txt; TWO=/results/smoke-two.txt
run exec 1 /data/$DS/test.csv /data/$DS/ground_truth.csv 10
run exec 2 $ONE 10; run exec 3 $TWO 2; run exec 4 $TWO 10; run exec 5 $ONE $RADIUS; run exec 6 $TWO $RADIUS
run exec 7 $ONE $HALF $RADIUS; run exec 8 $TWO $RADIUS; run exec 9 $TWO; run exec 10 0 4
run exec 11 5 $ONE $HALF; run exec 12 $TWO 10; run exec 3 $TWO 2,3
echo "-- errors must exit non-zero:"; run exec 99; run exec 2 $TWO 10; run exec 10 5 1
