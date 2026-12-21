"""Build the vector index on the loaded collection (the index part of schema.py)."""

import sys

import common
import config


def run(ds: config.Dataset, server=None) -> dict:
    out = (server or common.Server()).call("index", {"dataset": ds.name})
    print(f"{out['index_type']} {out['index_params']} built in {out['index_s']:.1f}s")
    return out


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    run(config.get_dataset(argv[0] if argv else config.default_dataset()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
