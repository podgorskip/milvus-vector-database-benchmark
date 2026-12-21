#!/usr/bin/env bash

# Leaves the shared server clean after a run: removes only what THIS project created
# (containers, volumes, network milvus-net, image milvus-bench, ./milvus-data). Keeps results/ and never touches data/.

# Usage: COMPOSE="podman compose" scripts/server_cleanup.sh        (Docker: scripts/server_cleanup.sh)

cd "$(dirname "$0")/.."
COMPOSE=${COMPOSE:-docker compose}
ENGINE=${ENGINE:-$(echo "$COMPOSE" | awk '{print $1}')}   # docker | podman

$COMPOSE down --volumes --remove-orphans --rmi local
$ENGINE rm -f milvus-project-db-1 milvus-project-dbapi-1 2>/dev/null
$ENGINE network rm milvus-net 2>/dev/null
$ENGINE rmi -f localhost/milvus-bench 2>/dev/null
$ENGINE rmi -f docker.io/milvusdb/milvus:v2.5.10 2>/dev/null
rm -rf milvus-data/*
echo "--- left on the server (check that nothing of yours remains):"
$ENGINE ps -a --filter name=milvus
$ENGINE network ls | grep -i milvus
$ENGINE volume ls | grep -i milvus
$ENGINE images | grep -i milvus
echo "cleaned: project containers, volumes, network and images removed, ./milvus-data deleted; results/ and data/ kept"
