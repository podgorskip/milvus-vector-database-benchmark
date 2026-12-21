#!/usr/bin/env bash

# Populate and benchmark every dataset, one after another, on one stack (one collection at a time:
# each dataset is loaded, benchmarked, then cleaned). Stops at the first failure.
# For the agreed measured cycle use `./db test <dataset>` instead.
# Usage: scripts/run_all.sh [dataset ...]        (default: all four; Podman: COMPOSE="podman compose" scripts/run_all.sh)

cd "$(dirname "$0")/.."
COMPOSE=${COMPOSE:-docker compose}
DATASETS=${*:-cohere-small-100k nytimes-256-angular ccnews-nomic-768-normalized glove-200-angular}

$COMPOSE up -d --wait db dbapi || exit 1
for ds in $DATASETS; do
  export DATASET=$ds
  echo "=== $ds"
  $COMPOSE run --rm populate || exit 1
  $COMPOSE run --rm benchmark || exit 1
  $COMPOSE run --rm benchmark db clean || exit 1
done
$COMPOSE down
