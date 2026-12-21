# Scripts reference

All scripts are in `scripts/` and run inside the single image built from the `Dockerfile`: `server.py` in the
`dbapi` container (next to the `db` Milvus container, same network and pid namespace), everything else in the
client container (`docker compose run --rm <service> ...`). `DB_URL` points the client at the wrapper,
`MILVUS_URI` the wrapper at Milvus, `DB_DIR` at the (read-only) Milvus data directory used for sizes.

Pipeline: `download.py` → `populate.py` (= `schema.py` part, `load.py`, `index.py`, `check.py`) → `bench.py`; goals via `db.py`.

| file | runs in | purpose |
|---|---|---|
| `config.py` | both | dataset registry (rows, dim, queries, ground-truth size, query radius), paths, index type/params, protocol constants, CSV columns. Fixed collection name `TABLE`. `$DATASET` only selects the dataset of populate/bench. |
| `common.py` | client | CSV readers, `Server` (keep-alive JSON client of the db server), result CSV append, env info |
| `server.py` | dbapi | single-threaded HTTP server, one JSON POST per operation (`schema`, `load`, `index`, `check`, `size`, `mem`, `clean`, `goal`, `info`, `health`) |
| `dbops.py` | dbapi | everything that touches Milvus: populate steps, memory sampler, queries 1–12 |
| `schema.py` | dbapi | DDL: SCHEMA PART (collection) and INDEX PART (FLAT, COSINE) |
| `download.py` | client | fetches train/test/ground_truth CSVs into `/data` (resumes, verifies size and header); `docker compose run --rm download [dataset\|all]` |
| `load.py`, `index.py`, `check.py` | client | thin callers of the server operations; each can run alone |
| `populate.py` | client | schema → load → index (FLAT) → check; also what `db load` runs, appends one row to `build.csv` |
| `bench.py` | client | times queries 2, 3, 5, 7, 8 (first 100 test vectors, one warm-up pass, 3 timed passes), checks query 1 recall; writes `query.csv` and `env-<table>.json` |
| `db.py` | client | the `db load|clean|exec` CLI (`db help` lists the queries) |
| `metrics.py` | client | recall and percentile helpers; `python scripts/metrics.py` runs a self-test |
| `clean.sh` | host | `compose down`, deletes `./db` and the result files, never `data/` |
| `server_cleanup.sh` | host | after a run on the shared server: removes this project's containers, volumes, network, images and `./db`; keeps `results/` and `data/`; no `system prune` |
| `run_all.sh` | host | populate, benchmark and clean each dataset in turn, on one stack |
| `runtest.py` | client | `db test`: reads the test plan, runs load, queries, clean, measures each step, writes `results/test_*.csv` |
| `../db` | host | the agreed CLI entry point: translates file paths and runs `db` in the `client` container |
| `peek_data.py` | any | prints the head of every CSV under a data directory |

Query semantics are in README section 7. Exit codes of `db`: 0 ok, 1 runtime or server error, 2 bad usage.
