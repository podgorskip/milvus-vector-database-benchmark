"""Post-load checks: row count, dimension, ~10 random ids compared exactly to train.csv."""

import sys

import common
import config


def run(ds: config.Dataset, server=None) -> list:
    """Return the list of failure strings (empty == ok)."""
    out = (server or common.Server()).call("check", {"dataset": ds.name})
    print(f"rows={out['rows']} sampled ids={out['ids']} -> {'OK' if not out['fails'] else 'FAIL'}")
    return out["fails"]


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    fails = run(config.get_dataset(argv[0] if argv else config.default_dataset()))
    for m in fails:
        print("FAIL:", m)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
