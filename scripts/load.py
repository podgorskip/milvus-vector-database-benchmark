"""Load the train vectors of a dataset into its collection (the server reads /data/<dataset>/train.csv)."""

import sys

import common
import config


def run(ds: config.Dataset, server=None) -> dict:
    out = (server or common.Server()).call("load", {"dataset": ds.name})
    print(f"loaded {out['rows']} rows into {ds.table} in {out['ingest_s']:.1f}s")
    return out


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    run(config.get_dataset(argv[0] if argv else config.default_dataset()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
