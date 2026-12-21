#!/usr/bin/env bash

# Stops the containers, then deletes the Milvus databases (./milvus-data) and the result files (results/*.csv, results/env-*.json).
# Never touches data/. Podman: COMPOSE="podman compose" scripts/clean.sh

cd "$(dirname "$0")/.."
COMPOSE=${COMPOSE:-docker compose}
$COMPOSE down --remove-orphans || exit 1
rm -rf milvus-data/*
rm -f results/*.csv results/env-*.json
echo "cleaned: containers stopped, ./milvus-data and result files deleted (data/ untouched)"
