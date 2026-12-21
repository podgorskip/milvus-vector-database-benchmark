"""db -- CLI of the vector benchmark (client side; the work runs in the db container).

  db load <dataset>                 create the table, load train.csv, build the (exact FLAT) index, check
  db exec <query> <params...>       run a query on the data currently in the database, print the result
  db clean                          empty the table and drop it
  db test <dataset> [--plan FILE]   load -> the queries of the test plan -> clean, each step measured;
                                    prints a summary and the path of the CSV file with the results

There is one table (`vectors`) for every dataset; `db load` replaces whatever was in it.
<dataset> is cohere, nytimes, ccnews or glove (or the full name, or a path to its folder or one of its files).
The test plan defaults to <dataset folder>/test_plan.txt: one `db exec` parameter line per query
(query number, then its parameters; paths relative to the plan; '#' starts a comment). <vector_file> holds one
comma-separated vector (a single line); <vectors_file> holds one comma-separated vector per line.
Everything is exact (cosine distance = 1 - cosine similarity). Vectors are printed one per line,
comma separated. Exit code: 0 ok, 1 failure, 2 bad usage.

  db exec 1 <test.csv> <ground_truth.csv> [k]    recall@k of all test queries against the ground truth
                                                 (the files must be readable in the db container, i.e. under /data)
  db exec 2 <vector_file> <k>                    k nearest neighbors of the vector
  db exec 3 <vectors_file> <k_list>              k nearest neighbors of each vector, k lines per vector;
                                                 k_list: one k for all, or one k per vector (comma separated, e.g. 2,3)
  db exec 4 <vectors_file> <k>                   k nearest of the whole set, k in total (distance to the nearest member)
  db exec 5 <vector_file> <distance>             all vectors within the distance (inclusive), at most 16,384
  db exec 6 <vectors_file> <distance>            first line: count per input vector (comma separated); then those vectors
  db exec 7 <vector_file> <r_min> <r_max>        all vectors at distance r_min..r_max (inclusive), at most 16,384
  db exec 8 <vectors_file> <distance>            per input vector: mean,median,stddev,variance of distances inside the sphere
  db exec 9 <vectors_file>                       the vector nearest to the midpoint of the 2 vectors in the file
  db exec 10 <id_from> <id_to>                   the vectors with ids id_from..id_to (inclusive)
  db exec 11 <k> <vector_file> <m>               reverse kNN: of the m nearest vectors of the vector, those that have it among their k nearest
  db exec 12 <vectors_file> <k>                  outlier: the input vector with the largest distance to its k-th nearest neighbor
"""

import sys

import common
import config
import populate

HELP = __doc__


class UsageError(Exception):
    pass


def _int(s, name, lo, hi=None):
    try:
        v = int(s)
    except ValueError:
        raise UsageError(f"{name} must be an integer, got {s!r}")
    if v < lo or (hi is not None and v > hi):
        raise UsageError(f"{name} must be in [{lo}, {hi if hi is not None else 'inf'}], got {v}")
    return v


def _float(s, name, lo=0.0, hi=2.0):
    try:
        v = float(s)
    except ValueError:
        raise UsageError(f"{name} must be a number, got {s!r}")
    if not lo <= v <= hi:
        raise UsageError(f"{name} must be in [{lo}, {hi}], got {v}")
    return v


def read_vectors(path, dim):
    """One vector per non-empty line; brackets and a trailing comma are tolerated."""
    try:
        with open(path) as f:
            lines = [l.strip().strip("[]").rstrip(",") for l in f if l.strip()]
    except OSError as e:
        raise UsageError(f"cannot read {path}: {e}")
    if not lines:
        raise UsageError(f"{path} holds no vectors")
    try:
        vecs = [[float(x) for x in l.split(",")] for l in lines]
    except ValueError:
        raise UsageError(f"{path}: not a comma-separated list of numbers")
    for n, v in enumerate(vecs, 1):
        if len(v) != dim:
            raise UsageError(f"{path} line {n}: dimension {len(v)}, expected {dim}")
    return vecs


def _spec(ds):
    many = lambda s: read_vectors(s, ds.dim)
    one = lambda s: _exactly(many(s), s, 1)[0]
    two = lambda s: _exactly(many(s), s, 2)
    k = lambda s: _int(s, "k", 1, ds.max_k)
    klist = lambda s: [k(x) for x in s.split(",")]
    dist = lambda s: _float(s, "distance")
    rid = lambda s: _int(s, "id", 0, ds.rows - 1)
    path = lambda s: s
    return {
        1: ([path, path, k], 2),
        2: ([one, k], 2),
        3: ([many, klist], 2),
        4: ([many, k], 2),
        5: ([one, dist], 2),
        6: ([many, dist], 2),
        7: ([one, lambda s: _float(s, "r_min"), lambda s: _float(s, "r_max")], 3),
        8: ([many, dist], 2),
        9: ([two], 1),
        10: ([rid, rid], 2),
        11: ([lambda s: _int(s, "k", 1, config.RADIUS_MAX_HITS - 1), one, lambda s: _int(s, "m", 1, ds.rows)], 3),
        12: ([many, k], 2),
    }


def _exactly(vecs, path, n):
    if len(vecs) != n:
        raise UsageError(f"{path} must hold exactly {n} vector{'s' if n > 1 else ''}, found {len(vecs)}")
    return vecs


def parse_args(argv, ds):
    """Returns (query, params) validated for dataset ds."""
    if not argv:
        raise UsageError("missing query number")
    try:
        q = int(argv[0])
    except ValueError:
        raise UsageError(f"unknown query {argv[0]!r}")
    spec = _spec(ds)
    if q not in spec:
        raise UsageError(f"unknown query {q}")
    parsers, required = spec[q]
    if not required <= len(argv) - 1 <= len(parsers):
        raise UsageError(f"query {q} needs {required if required == len(parsers) else f'{required}-{len(parsers)}'} parameters")
    params = [p(a) for p, a in zip(parsers, argv[1:])]
    if q == 7 and params[1] > params[2]:
        raise UsageError("r_min must not be larger than r_max")
    if q == 10 and params[0] > params[1]:
        raise UsageError("id_from must not be larger than id_to")
    return q, params


def loaded_dataset(srv) -> config.Dataset:
    """The dataset currently in the database (queries need no dataset name)."""
    name = srv.call("loaded")["dataset"]
    if not name:
        raise common.ServerError("nothing is loaded; run `db load <dataset>` first")
    return config.get_dataset(name)


def run(argv) -> int:
    if not argv:
        raise UsageError("missing command (load, exec, clean or test)")
    cmd, rest = argv[0], argv[1:]
    if cmd == "load":
        if len(rest) != 1:
            raise UsageError("load needs one parameter: the dataset")
        return populate.run(config.resolve_dataset(rest[0]))
    if cmd == "clean":
        if rest:
            raise UsageError("clean takes no parameters")
        out = common.Server().call("clean")
        print(f"dropped table {out['table']}" if out["dropped"] else "the database is already empty")
        return 0
    if cmd == "test":
        import runtest
        return runtest.main(rest)
    if cmd != "exec":
        raise UsageError(f"unknown command {cmd!r}")
    srv = common.Server()
    ds = loaded_dataset(srv)
    q, params = parse_args(rest, ds)
    out = srv.call("goal", {"dataset": ds.name, "goal": q, "params": params})
    if out["lines"]:
        print("\n".join(out["lines"]))
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("help", "-h", "--help"):
        print(HELP)
        return 0
    if not argv:
        print(HELP)
        return 2
    try:
        return run(argv)
    except (UsageError, common.ServerError) as e:
        usage = isinstance(e, UsageError) or e.usage
        print(f"error: {e}" + ("\n(run 'db help' for usage)" if usage else ""), file=sys.stderr)
        return 2 if usage else 1
    except KeyError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
