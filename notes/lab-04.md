## Laboratory 4: Queries, Goals & Metrics

> Updated for the new common baseline (see README.md). The first version of this note (4 goals, k-means, HNSW on standalone Milvus) is in the git history.

### 4.1 Goals
Goals 1–7, 10, 11 and 13–17 of the baseline, all run through `db <goal> <params...>`; the list with the Milvus call behind each goal is in README section 7. Goals 8, 9 and 12 are dropped or undefined; k-means and clustering were rejected, so there is no clustering goal.

`search()` is the ANN call (k nearest by COSINE, `ef` sets the HNSW search width); `query()` is a scalar lookup with no vector math (fetch by id, `count(*)` on an id range).

### 4.2 Metrics
- **Recall@k** (k = 10, 100): overlap of returned ids with the ground truth, divided by k, averaged over the first 1,000 test queries (`metrics.py::mean_recall`).
- **Latency** p50/p95/p99 over 3,000 timed queries after 200 warm-up queries, measured by the client around the whole call; `db_p*` is the time of the search call inside the db container.
- **Ingestion and index time**, **database size** (`db_mb`, `index_mb`) and **peak memory** (psutil, sum over the db container, every 100 ms) in `build.csv`.
- Headline: latency at the lowest `ef` with recall@10 ≥ 0.95.
