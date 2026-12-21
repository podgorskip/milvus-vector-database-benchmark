# Milvus vector benchmark — group 15

Patryk Podgórski. <br>
Course: Advanced Database Systems 2026 (AGH).

## 1. Choice of technology
**Milvus standalone** v2.5.10 with an exact **FLAT** index (brute force, metric COSINE; approximate indexes are not allowed), client in Python (`pymilvus` 2.5).
- Standalone runs in **one container**: embedded etcd and local storage (`ETCD_USE_EMBED`, `COMMON_STORAGETYPE=local`), so no separate etcd/MinIO containers.
- I first built the project on **Milvus Lite** (embedded, no HNSW, IVF_FLAT only). It costs a fixed ~17 ms per query on 100k rows and ~52 ms on 290k, whatever the search setting, against about 1–2 ms on standalone, so I switched. (An HNSW version with an `ef` sweep is in the git history.)

## 2. Architecture
```
client container (1 core, 2 GB)            db side (4 cores; db 12 GB + wrapper 4 GB)
  populate.py / bench.py / runtest.py (db CLI) --HTTP-->  dbapi: server.py -> dbops.py --gRPC localhost:19530--> db: Milvus standalone
  reads /data/*/test.csv, ground_truth.csv     (same network + pid namespace as db)                    (embedded etcd, /var/lib/milvus)
  writes /results/*.csv                        reads /data/*/train.csv, times searches, psutil
```
- `db` is the database container (`milvusdb/milvus`). `dbapi` is a small wrapper process that shares the `db` network and pid namespace and has the same cores (`network_mode` and `pid` = `container:g15-milvus-db`). It loads the data, times each search inside the database side (`db_*` columns), samples memory and computes the statistics of query 8 (Milvus has no aggregation).
- The client container runs `populate`, `benchmark` and the `db` CLI. It times each call end to end, including the HTTP hop to the wrapper.
- Peak memory = RSS summed over all processes of the db container (Milvus, embedded etcd), sampled every 100 ms with psutil through the shared pid namespace.
- Limits: `12 GB` db, `4 GB` wrapper, `2 GB` client; swap off (`memswap_limit = mem_limit`). CPU pinning is off by default because rootless Podman on the course server has no cpuset controller; where available set `DB_CPUSET=0-3 CLIENT_CPUSET=4` (db and wrapper on cores 0-3, client on 4). `DB_MEM` overrides the db memory. Images are fully qualified (Podman does not prompt for short names) and containers use `label=disable` so SELinux does not block the bind mounts.
- One stack and one collection (`vectors`) for all datasets, as the agreed CLI requires: `db load` replaces what is in it, the loaded dataset's name is stored in the collection description, so `db exec` and `db clean` need no dataset name. The Milvus data lives in `./milvus-data` (never committed; dropped data is garbage-collected after 30 s, see `docker/user.yaml`). Database size is the size of that directory.

## 3. Prerequisites
Docker (or Podman) with Compose, Linux, ≥ 5 free cores and ≥ 17 GB RAM. Datasets in `~/ADB/<dataset>/{train,test,ground_truth}.csv`, `inputs/{vector,pair,set}.csv` and `test_plan.txt` (mounted read-only as `/data`; `DATA_HOST` points elsewhere, e.g. `DATA_HOST=./data`). Query input files may be anywhere under `~` (`FILES_HOST`, mounted as `/host`). Versions are pinned: `milvusdb/milvus:v2.5.10`, `uv==0.11.25`, Python deps in `uv.lock`.

## 4. Installation and setup
```bash
docker compose build
docker compose run --rm download            # only off the course server: fetches DATASET into ./data
```
Select the dataset with `DATASET` (default `cohere-small-100k`): `cohere-small-100k`, `nytimes-256-angular`, `glove-200-angular`, `ccnews-nomic-768-normalized`. `pubmed-arxiv` and `uform-wiki-1m` are excluded.

## 5. User manual and reproduction
The agreed CLI is the script `./db` in the repository root (it starts the stack if needed and runs the CLI in the `client` container; Podman: `COMPOSE="podman compose" ./db ...`):
```bash
./db load glove                               # table `vectors` <- train.csv (schema, load, FLAT index, checks) -> results/build.csv
./db exec 2 ~/ADB/glove-200-angular/inputs/vector.csv 10     # query 2 on the data in the database; no dataset name
./db clean                                    # empty the table and drop it
./db test glove                               # load -> queries of ~/ADB/<dataset>/test_plan.txt -> clean, measured
```
Dataset names: `cohere`, `nytimes`, `ccnews`, `glove` (or the full names). Relative and absolute input paths work; `./db` translates them to container paths. After a change in `scripts/`, rebuild: `docker compose up -d --build client dbapi`.

`db test <dataset> [--plan FILE]` reads the plan (one `db exec` parameter line per query, paths relative to the plan, `#` comments), checks every line, then runs load, each query once (results not printed) and clean. It prints a summary and the path of `results/test_<dataset>_<time>.csv` with one row per step: `time_ms` (client clock around the step only), `cpu_ms` (CPU time of the db container's processes, all cores, from `/proc` through the shared pid namespace), `cores` (= cpu/time), `ram_peak_mb` (peak summed RSS of the db container's processes, sampled every 100 ms), `throughput` (query vectors per second: Q1 all test vectors, a set file its vectors, otherwise 1; load: rows per second). Load = schema + insert + FLAT index; the post-load check is not timed.

Benchmark of the course report (compose services, one dataset at a time via `DATASET`):
```bash
export DATASET=glove-200-angular
docker compose up -d --wait db dbapi
docker compose run --rm populate                       # = db load, also written to results/build.csv
docker compose run --rm benchmark                      # the 5 timed queries -> results/query.csv, env-<dataset>.json
docker compose run --rm benchmark db clean
docker compose down                                    # the data stays in ./milvus-data
scripts/clean.sh                                       # down, delete ./milvus-data and the result files (never the datasets)
```
- **All datasets:** `scripts/run_all.sh [dataset ...]` populates, benchmarks and cleans each dataset in turn on one stack.
- **By hand with files:** `manual-tests/q01.sh` … `q12.sh` run each query on generated input files (the first test vectors of the dataset, in `manual-tests/inputs/<dataset>/`), `manual-tests/run_all.sh` runs all twelve. The stack must be up and the dataset (`DATASET`) loaded (`./db load ...`); the scripts only talk to the running stack. Example: `DATASET=nytimes-256-angular manual-tests/q05.sh 0.2`.
- To switch dataset just `./db load <other>` (it replaces the table). If `load` fails with `node not match`, `./milvus-data` holds Milvus metadata of an earlier container: `docker compose down`, delete `./milvus-data` and load again.
- Query input files must be visible in the client container (`/results`, `/data` and `/manual-tests` are mounted); query 1 reads its files in the wrapper (`dbapi`), which sees `/data` and `/host`. Seeds are fixed (`config.SEED = 42`).

`bench.py` follows the professor's request to time only the 5 queries that best show performance: 2 (single kNN, k = 10 and 100), 3 (kNN of a set of 10, k = 10 and 100), 5 (sphere), 7 (donut) and 8 (batch analytics of 10 vectors). Parameters are the first 100 test vectors (the first 10 for sets); the radius is the dataset's `radius` (r/2 and r for the donut). One warm-up pass of each parameter set is ignored, then 3 timed passes, each call timed one at a time. After the timing, query 1 checks recall@`max_k` over the whole test set against `ground_truth.csv` (must be 1.0; queries whose ground truth has no distances, e.g. zero vectors, are skipped).

### Result files (`results/`)
- `build.csv`: group, system, version, dataset, ingest_s, index_s, index_type, db_mb, index_mb, peak_mem_mb, cpu, cores, ram_gb, date. `db_mb` is the size of the Milvus data directory after the index is built, `index_mb` the size of its `index_files` directories; `peak_mem_mb` covers schema, load and index.
- `query.csv`: group, system, version, dataset, goal, parameters, calls, query_ms (mean client-side time of a call), db_query_ms (mean time inside the db container).
- `env-<table>.json` (extra): library versions, protocol, query 1 recall and the peak memory during the queries.

## 6. Database design (DDL)
`scripts/schema.py` has the two marked parts: **SCHEMA PART** (before loading) and **INDEX PART** (after loading).

| column | type | meaning |
|---|---|---|
| `id` | INT64, primary key, no auto id | 0-based row position in train.csv |
| `vector` | FLOAT_VECTOR(dim), float32 | the embedding, dim from the dataset |

Table name: dataset name with `-` → `_` (e.g. `glove_200_angular`). Index: `FLAT` (exact), metric `COSINE`, no parameters. The index is created after loading (asynchronously, the client polls until all rows are indexed) and its time is reported as `index_s`; ingestion time includes the flush.

## 7. Queries
CLI: `db load <dataset>`, `db exec <query> <params...>` (on the data in the database), `db clean`, `db test <dataset>`, `db help`. All queries are exact. A vector file holds one comma-separated vector per line (`vector_file`: one line). Output is one vector per line, comma separated. Failures exit non-zero (2 = bad usage). Radii and k are limited to the dataset's values; sphere queries return at most 16,384 hits (the Milvus search limit).

| query | what and how |
|---|---|
| `db exec 1 <test.csv> <ground_truth.csv> [k]` | recall@k (default `max_k`) of every test query against the ground truth, one FLAT search per query. Prints one number, 1.0 expected. |
| `db exec 2 <vector_file> <k>` | k nearest neighbors of the vector |
| `db exec 3 <vectors_file> <k_list>` | query 2 for each vector, k lines per vector; `k_list` is one k for all vectors or one k per vector, comma separated (`2,3`: 2 lines for the first vector, 3 for the second) |
| `db exec 4 <vectors_file> <k>` | k nearest of the whole set, k in total: distance to the **nearest member** (definition a), each vector counted once |
| `db exec 5 <vector_file> <distance>` | all vectors within the cosine distance (inclusive): search widened until a hit beyond the radius appears |
| `db exec 6 <vectors_file> <distance>` | first line: number of vectors within the distance of each input (comma separated); then those vectors, input by input |
| `db exec 7 <vector_file> <r_min> <r_max>` | all vectors with r_min <= distance <= r_max (inclusive) |
| `db exec 8 <vectors_file> <distance>` | per input vector one line `mean,median,stddev,variance` (population) of the distances inside its sphere, computed in the wrapper (Milvus has no aggregation); `nan,nan,nan,nan` for an empty sphere |
| `db exec 9 <vectors_file>` | the file holds 2 vectors; prints the stored vector nearest to unit(unit(a)+unit(b)) |
| `db exec 10 <id_from> <id_to>` | the vectors with ids id_from..id_to (inclusive), by id, in id order |
| `db exec 11 <k> <vector_file> <m>` | reverse kNN: among the m nearest vectors of the input V, those that have V among their k nearest neighbors (fewer than k other stored vectors are closer to them than V; a tie with the k-th counts as in). k up to 16383; a larger m finds more; one extra search per candidate. Nearest to V first |
| `db exec 12 <vectors_file> <k>` | outlier: the input vector with the largest cosine distance to its k-th nearest stored vector (an identical stored vector is the 1st neighbor); ties: first in the file; prints one vector |

Cancelled in class: tunnel, intra/cross-cluster, ANN, Monte Carlo, near duplicates. Distance is `1 - COSINE similarity`.

## 8. Design and implementation process
1. Lab 2–3: technology choice and schema ([notes/lab-02.md](notes/lab-02.md), [notes/lab-03.md](notes/lab-03.md)).
2. Lab 4: first goals/metrics with standalone Milvus + HNSW, three containers ([notes/lab-04.md](notes/lab-04.md)).
3. Common baseline: db container plus client container, wrapper server (`dbapi`), result files, k-means removed. First implemented on Milvus Lite (IVF_FLAT), then moved back to standalone because of Lite's per-query cost. At this point the project used HNSW and an `ef` sweep to reach recall 0.95 (git history).
4. Class decisions of 2026-12-08 (`NEXT_STEPS.md`): approximate indexes are not allowed unless the database has no exact one, so the index became `FLAT` (exact); the query list was renumbered to 1–12 (tunnel cancelled); inputs are vector files and outputs are vectors; the CLI became `db load|exec|clean|test` (one table `vectors` for all datasets, no dataset name in `exec` and `clean`, measured `db test`); `pubmed-arxiv` was dropped; only 5 queries are timed (2, 3, 5, 7, 8).
5. Hardening after the first full runs: a failed load had left the old HNSW collections in place and the benchmark ran on them (recall 0.86–0.99), so the server now refuses to query a collection whose index is not `FLAT`, and `db load` explains stale Milvus metadata. Q1 got the baseline's tie tolerance (1e-5). The timing follows the baseline protocol (one warm-up pass, three timed passes).
6. Script reference: [docs/scripts.md](docs/scripts.md).

## 9. Roles
Patryk Podgórski - all the work alone: technology choice, schema and DDL, the wrapper server, the CLI and all twelve queries, the benchmark, the container setup and this documentation.

## 10. Results (local laptop)
Run of 2026-12-08 on a MacBook (Apple silicon, Docker with the limits above: db 4 cores / 12 GB, client 1 core), **not** on the course server, so not comparable with other groups. Index: `FLAT` (exact). Raw numbers: `results/build.csv`, `results/query.csv`, `results/env-<table>.json`.

Build (`index_mb` is 0 because FLAT writes no separate index files):

| dataset | rows × dim | ingest (s) | index (s) | db (MB) | peak mem (MB) |
|---|---|---|---|---|---|
| cohere-small-100k | 100,000 × 768 | 13.4 | 2.0 | 1056 | 1738 |
| nytimes-256-angular | 290,000 × 256 | 13.3 | 2.0 | 1031 | 1795 |
| ccnews-nomic-768-normalized | 495,328 × 768 | 56.2 | 2.0 | 4725 | 2867 |
| glove-200-angular | 1,183,514 × 200 | 38.7 | 2.0 | 3017 | 2446 |

Query time: mean client-side time of one call in ms (db-side time in brackets). Protocol: one ignored warm-up pass of each parameter set, then 3 timed passes, one call at a time. Q2, Q5 and Q7 use the first 100 test vectors (300 timed calls); Q3 and Q8 use a set of the first 10 test vectors (3 timed calls). Radius: 0.142, 0.604, 0.198, 0.563 (cohere, nytimes, ccnews, glove); Q7 uses r/2 to r.

| query | cohere | nytimes | ccnews | glove |
|---|---|---|---|---|
| Q2 kNN, k=10 | 9.6 (9.1) | 8.4 (8.1) | 25.5 (24.8) | 16.1 (15.7) |
| Q2 kNN, k=100 | 25.6 (23.8) | 14.4 (13.6) | 48.3 (45.9) | 20.6 (19.9) |
| Q3 kNN of 10 vectors, k=10 | 95.0 (91.7) | 84.6 (83.2) | 255.6 (251.9) | 166.9 (165.7) |
| Q3 kNN of 10 vectors, k=100 | 262.5 (244.0) | 141.7 (134.9) | 413.6 (394.9) | 199.8 (195.2) |
| Q5 sphere | 28.4 (26.5) | 10.2 (9.8) | 35.4 (34.0) | 35.5 (34.0) |
| Q7 donut | 28.5 (26.6) | 10.2 (9.8) | 34.1 (32.7) | 35.7 (34.3) |
| Q8 analytics, 10 vectors | 91.5 (89.6) | 71.8 (71.0) | 236.3 (234.2) | 212.0 (211.2) |

Q1 (recall@100 of the whole test set against `ground_truth.csv`, exact search, ties within 1e-5 accepted; not timed): cohere 1.0, ccnews 1.0, glove 1.0, nytimes 0.9991. The 9 nytimes queries without ground-truth distances (zero vectors, cosine undefined) are now skipped, so the number is over the other 9,991 queries; the table value of 0.9991 was measured before this change and counted them as misses.

Reading the numbers: an exact search scans every vector, so the time follows rows × dimension (ccnews, 495k × 768, is the slowest per call; nytimes, 290k × 256, among the fastest). Q3 and Q8 are 10 searches in one call. The client–db gap is about 0.3–2.5 ms for single calls, and up to about 19 ms for the largest Q3 results, where the vectors are sent back as JSON.

## 11. Results (course server)
TODO: to be added after the run on the course server (16 cores, 64 GB, Podman; the same commands and the same tables as in section 10).

## 12. Self-evaluation
- Milvus `FLAT` is exact, so no accuracy setting or recall threshold is needed; Q1 confirms it (1.0; the 9 nytimes zero-vector queries have no ground-truth distance and are skipped).
- Exact search is a full scan per query, so latency grows with the data (about 25 ms for k=10 on 495k × 768 vectors; HNSW earlier gave 1–3 ms, at 95% recall). That is the price of exactness.
- Sphere queries (Q5–Q8) use top-k search plus a distance filter and are capped at 16,384 hits, so very large spheres are truncated (e.g. cohere at distance 0.3). At the benchmark radii the results are far below the cap. Milvus range search could remove it.
- The wrapper adds an HTTP hop and JSON serialization; it is visible in the gap between the two timings.
- Q3 and Q8 are timed on 3 calls only (the baseline protocol of 3 timed passes), so they are noisier than Q2, Q5 and Q7.
- The benchmark sends vectors to the wrapper directly. The `db exec` CLI, which reads vector files, adds container start-up time per call (a second or more), so it is not used for timing; the same queries are checked by hand with `manual-tests/`.
- Q6 output is my reading of the spec (counts line, then vectors); Q4 uses the nearest-member definition; Q11 takes its candidates from the m nearest vectors of the input (the agreed `k, vector, m`, as in the shared test plan).
- The results in section 10 are from a laptop; the server results (section 11) are still to be added.
