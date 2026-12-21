"""Populate (also `db load`): schema -> load -> index (FLAT) -> check, then append one row to build.csv.

Usage: python scripts/populate.py [dataset]     (dataset defaults to $DATASET)
Peak memory is the RSS of all processes of the db container, sampled every 100 ms by the server
during schema, load and index.
"""

import sys

import check
import common
import config
import index
import load


def run(ds: config.Dataset) -> int:
    srv = common.Server()
    info = srv.call("info")
    print(f"populate {ds.name} -> {ds.table}")
    srv.call("mem", {"dataset": ds.name, "action": "start", "label": "build"})
    srv.call("schema", {"dataset": ds.name})
    ingest = load.run(ds, srv)
    built = index.run(ds, srv)
    peak = srv.call("mem", {"dataset": ds.name, "action": "stop", "label": "build"})["peak_mem_mb"]
    size = srv.call("size", {"dataset": ds.name})
    fails = check.run(ds, srv)
    if fails:
        print("check FAILED:", *fails, sep="\n  ")
        return 1
    row = {"group": config.GROUP, "system": config.SYSTEM, "version": info["milvus"],
           "dataset": ds.name, "ingest_s": ingest["ingest_s"], "index_s": built["index_s"],
           "index_type": config.INDEX_TYPE, "db_mb": size["db_mb"], "index_mb": size["index_mb"],
           "peak_mem_mb": peak, **common.env_info()}
    common.append_csv("build.csv", config.BUILD_COLS, row)
    print("build.csv:", {k: row[k] for k in config.BUILD_COLS})
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    try:
        ds = config.resolve_dataset(argv[0] if argv else config.default_dataset())
    except KeyError as e:
        sys.exit(f"error: {e.args[0]}")
    return run(ds)


if __name__ == "__main__":
    sys.exit(main())
