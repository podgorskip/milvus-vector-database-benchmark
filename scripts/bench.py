"""Query benchmark: the 5 queries that best show the performance (2, 3, 5, 7, 8), written to query.csv.

Parameters are test vectors of the dataset. Protocol (baseline section 3): every parameter set is run
once and ignored (warm-up), then run PASSES times, one call at a time; query_ms is the mean client-side
time of a call over all timed calls, db_query_ms the mean time inside the database container.
"""

import argparse
import json
import os
import sys
import time

import common
import config

QUERIES = {
    2: "single kNN",
    3: "kNN of a set",
    5: "sphere",
    7: "donut",
    8: "batch analytics",
}


def workload(ds, vecs):
    """[(query, parameters text, [call params...])] for the 5 timed queries."""
    r = ds.radius
    singles, group = vecs, vecs[:config.BENCH_SET]
    plan = []
    for k in config.KS:
        if k <= ds.max_k:
            plan.append((2, f"vector k={k}", [[v, k] for v in singles]))
    for k in config.KS:
        if k <= ds.max_k:
            plan.append((3, f"{len(group)} vectors k={k}", [[group, k]]))
    plan.append((5, f"vector distance={r}", [[v, r] for v in singles]))
    plan.append((7, f"vector r_min={r / 2:.3f} r_max={r}", [[v, r / 2, r] for v in singles]))
    plan.append((8, f"{len(group)} vectors distance={r}", [[group, r]]))
    return plan


def timed(srv, ds, q, params):
    t0 = time.perf_counter()
    out = srv.call("goal", {"dataset": ds.name, "goal": q, "params": params})
    return (time.perf_counter() - t0) * 1000.0, out["db_ms"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset", nargs="?", default=config.default_dataset())
    ap.add_argument("--passes", type=int, default=config.PASSES)
    ap.add_argument("--queries", type=int, default=config.BENCH_QUERIES)
    args = ap.parse_args(argv)

    try:
        ds = config.resolve_dataset(args.dataset)
    except KeyError as e:
        sys.exit(f"error: {e.args[0]}")
    n = min(args.queries, ds.queries)
    vecs = [v for _, v in common.iter_vectors(ds.test_path, n)]
    if len(vecs) != n:
        sys.exit(f"expected {n} test vectors, got {len(vecs)}")

    srv = common.Server()
    info = srv.call("info")
    version = info["milvus"]
    print(f"{ds.name}: {n} test vectors, {config.INDEX_TYPE}, milvus {version}")
    srv.call("mem", {"dataset": ds.name, "action": "start", "label": "search"})

    for q, label, calls in workload(ds, vecs):
        for p in calls:  # warm-up pass: ignored
            timed(srv, ds, q, p)
        ms, db_ms = zip(*(timed(srv, ds, q, p) for _ in range(args.passes) for p in calls))
        row = {"group": config.GROUP, "system": config.SYSTEM, "version": version, "dataset": ds.name,
               "goal": q, "parameters": label, "calls": len(ms),
               "query_ms": sum(ms) / len(ms), "db_query_ms": sum(db_ms) / len(db_ms)}
        common.append_csv("query.csv", config.QUERY_COLS, row)
        print(f"  q{q} {QUERIES[q]} ({label}): {len(ms)} calls, {row['query_ms']:.2f} ms "
              f"(db {row['db_query_ms']:.2f} ms)", flush=True)

    t0 = time.perf_counter()
    rec = srv.call("goal", {"dataset": ds.name, "goal": 1, "params": [ds.test_path, ds.gt_path, ds.max_k]})
    print(f"  q1 recall@{ds.max_k} over {ds.queries} test queries: {rec['lines'][0]} "
          f"({time.perf_counter() - t0:.1f}s, not part of the timing)")
    peak = srv.call("mem", {"dataset": ds.name, "action": "stop", "label": "search"})["peak_mem_mb"]

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(config.RESULTS_DIR, f"env-{ds.slug}.json"), "w") as f:
        json.dump({**common.env_info(), **info, "dataset": ds.name, "index_type": config.INDEX_TYPE,
                   "protocol": {"warmup": "1 pass per parameter set", "passes": args.passes, "test_vectors": n, "set_size": config.BENCH_SET,
                                "threads": 1, "metric": ds.metric, "ks": config.KS},
                   "recall_q1": float(rec["lines"][0]), "peak_mem_search_mb": peak}, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
