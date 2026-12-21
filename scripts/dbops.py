"""Server-side operations, run next to the Milvus standalone container (same network and pid
namespace as the db container): populate steps, queries 1-12, memory sampling. The client
container reaches everything through server.py."""

import math
import os
import threading
import time

import numpy as np
from pymilvus import MilvusClient

import common
import config
import schema


class UsageError(Exception):
    pass


_client = None
_ready: set = set()


def server() -> MilvusClient:
    global _client
    if _client is None:
        _client = MilvusClient(uri=config.MILVUS_URI, timeout=600)
    return _client


def client(ds=None) -> MilvusClient:
    return server()


def loaded_dataset():
    """The dataset in the collection (its name is the collection description), or None if nothing is loaded."""
    c = server()
    if not c.has_collection(config.TABLE):
        return None
    name = c.describe_collection(config.TABLE).get("description") or ""
    try:
        return config.get_dataset(name)
    except KeyError:
        return None


def op_loaded():
    ds = loaded_dataset()
    return {"dataset": ds.name if ds else None}


def _loaded(ds):
    c = server()
    if ds.table not in _ready:
        if not c.has_collection(ds.table):
            raise RuntimeError(f"nothing is loaded; run `db load {ds.name}` first")
        itype = c.describe_index(ds.table, "vector").get("index_type")
        if itype != config.INDEX_TYPE:
            raise RuntimeError(f"{ds.table} has a {itype} index, expected {config.INDEX_TYPE} (exact search only); "
                               f"run `db load {ds.name}` again")
        c.load_collection(ds.table)
        _ready.add(ds.table)
    return c


def distance(similarity: float) -> float:
    """Milvus COSINE returns similarity; the baseline distance is 1 - similarity."""
    return 1.0 - float(similarity)


# ---------------------------------------------------------------- populate
def op_schema(ds):
    _ready.discard(ds.table)
    try:
        schema.create_collection(client(), ds)
    except Exception as e:
        if "node not match" in str(e):
            raise RuntimeError("Milvus metadata in ./milvus-data is stale (written by an earlier container). "
                               "Run `docker compose down`, delete ./milvus-data and load again") from None
        raise
    return {"table": ds.table}


def op_load(ds):
    c = client()
    per_call = config.insert_rows_per_call(ds.dim)
    done = 0
    t0 = time.perf_counter()
    chunk = []

    def flush_chunk():
        nonlocal done, chunk
        for i in range(0, len(chunk), per_call):
            c.insert(collection_name=ds.table, data=chunk[i:i + per_call])
        done += len(chunk)
        chunk = []
        print(f"  loaded {done}/{ds.rows} {time.perf_counter() - t0:.0f}s", flush=True)

    for rid, vec in common.iter_vectors(ds.train_path):
        if rid != done + len(chunk):
            raise RuntimeError(f"train.csv row id {rid} out of sequence (expected {done + len(chunk)})")
        chunk.append({"id": rid, "vector": vec})
        if len(chunk) >= config.LOAD_BATCH_ROWS:
            flush_chunk()
    if chunk:
        flush_chunk()
    if done != ds.rows:
        raise RuntimeError(f"train.csv had {done} rows != expected {ds.rows}")
    c.flush(ds.table)
    return {"ingest_s": round(time.perf_counter() - t0, 3), "rows": done}


def wait_built(c, ds, timeout_s: float = 6 * 3600):
    t0 = time.time()
    while True:
        d = c.describe_index(ds.table, "vector")
        total, indexed = int(d.get("total_rows", 0)), int(d.get("indexed_rows", 0))
        if d.get("state") == "Failed":
            raise RuntimeError(f"index build failed: {d}")
        if total > 0 and indexed >= total and int(d.get("pending_index_rows", 0)) == 0:
            return
        if time.time() - t0 > timeout_s:
            raise RuntimeError("index build timeout")
        time.sleep(2)


def op_index(ds):
    c = client()
    t0 = time.perf_counter()
    schema.create_index(c, ds)
    wait_built(c, ds)
    index_s = time.perf_counter() - t0
    c.load_collection(ds.table)
    _ready.add(ds.table)
    return {"index_s": round(index_s, 3), "index_type": config.INDEX_TYPE,
            "index_params": config.index_params(ds.rows)}


def op_check(ds):
    """Row count, dimension, and ~10 random ids compared with train.csv."""
    c = _loaded(ds)
    fails = []
    n = int(c.get_collection_stats(ds.table)["row_count"])
    if n != ds.rows:
        fails.append(f"row_count {n} != {ds.rows}")
    vf = next(f for f in c.describe_collection(ds.table)["fields"] if f["name"] == "vector")
    if int(vf["params"]["dim"]) != ds.dim:
        fails.append(f"dim {vf['params']['dim']} != {ds.dim}")
    ids = sorted(int(i) for i in np.random.default_rng(config.SEED).choice(ds.rows, size=10, replace=False))
    want = set(ids)
    from_csv = {}
    for rid, vec in common.iter_vectors(ds.train_path):
        if rid in want:
            from_csv[rid] = np.asarray(vec, dtype=np.float32)
            if len(from_csv) == len(want):
                break
    got = _fetch(ds, ids, missing_ok=True)
    for i in ids:
        if i not in got:
            fails.append(f"id {i} missing")
        elif not np.allclose(got[i], from_csv[i], rtol=1e-6, atol=1e-6):
            fails.append(f"id {i} vector differs")
    return {"rows": n, "ids": ids, "fails": fails}


def _dir_mb(path, only_named=None) -> float:
    total = 0
    for root, dirs, files in os.walk(path):
        if only_named and os.path.basename(root) != only_named and only_named not in root.split(os.sep):
            continue
        total += sum(os.path.getsize(os.path.join(root, f)) for f in files if os.path.exists(os.path.join(root, f)))
    return round(total / 1e6, 1)


def op_size(ds):
    """db_mb: the whole Milvus data dir (mounted read-only at DB_DIR; holds one dataset at a time);
    index_mb: everything under the index_files directories."""
    return {"db_mb": _dir_mb(config.DB_DIR), "index_mb": _dir_mb(config.DB_DIR, "index_files")}


def op_info(ds=None):
    from importlib.metadata import version
    import platform
    out = {"python": platform.python_version()}
    try:
        out["milvus"] = str(server().get_server_version()).lstrip("v")
    except Exception:
        out["milvus"] = "unknown"
    for mod in ("pymilvus", "numpy", "psutil"):
        try:
            out[mod] = version(mod)
        except Exception:
            out[mod] = "unknown"
    return out


# ---------------------------------------------------------------- memory sampling
class MemSampler:
    """Peak of the summed RSS of all processes in the db container, sampled every 100 ms."""

    def __init__(self):
        self.peak = 0
        self._stop = threading.Event()
        self._thread = None

    @staticmethod
    def total_rss() -> int:
        """Sum of RSS over the processes of the db container (shared pid namespace), not counting
        this wrapper process itself."""
        import psutil
        total = 0
        me = os.getpid()
        for p in psutil.process_iter():
            if p.pid == me:
                continue
            try:
                total += p.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return total

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.total_rss())
            self._stop.wait(config.MEM_SAMPLE_S)

    def start(self):
        self.peak = 0
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> float:
        self._stop.set()
        if self._thread:
            self._thread.join()
        self.peak = max(self.peak, self.total_rss())
        return round(self.peak / 1e6, 1)


def db_cpu_seconds() -> float:
    """CPU time (user + system, all cores) used so far by the processes of the db container, read from
    /proc (the wrapper shares the pid namespace). This wrapper's own process is not counted."""
    import psutil
    total = 0.0
    me = os.getpid()
    for p in psutil.process_iter():
        if p.pid == me:
            continue
        try:
            t = p.cpu_times()
            total += t.user + t.system
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total


_samplers: dict = {}
_cpu_start: dict = {}


def op_mem(ds, action, label="default"):
    if action == "start":
        _cpu_start[label] = db_cpu_seconds()
        _samplers.setdefault(label, MemSampler()).start()
        return {}
    peak = _samplers[label].stop()
    return {"peak_mem_mb": peak, "cpu_ms": round((db_cpu_seconds() - _cpu_start.get(label, 0.0)) * 1000, 1)}


# ---------------------------------------------------------------- search primitives
def _vec(v):
    return np.asarray(v, dtype=np.float32).tolist()


def search(ds, vec, limit) -> list:
    """[(id, cosine distance)] nearest first, exact (FLAT index). limit is capped by Milvus at 16384."""
    c = _loaded(ds)
    limit = min(limit, config.RADIUS_MAX_HITS)
    res = c.search(ds.table, data=[_vec(vec)], limit=limit, anns_field="vector", output_fields=[],
                   search_params={"metric_type": ds.metric, "params": {}})[0]
    return [(int(h["id"]), distance(h["distance"])) for h in res]


def _fetch(ds, ids, missing_ok=False) -> dict:
    """{id: vector} for the given ids, read in chunks."""
    ids = sorted(set(int(i) for i in ids))
    c = _loaded(ds)
    got = {}
    for lo in range(0, len(ids), 1000):
        chunk = ids[lo:lo + 1000]
        for r in c.query(ds.table, filter=f"id in {chunk}", output_fields=["id", "vector"], limit=len(chunk)):
            got[int(r["id"])] = np.asarray(r["vector"], dtype=np.float32)
    if not missing_ok:
        for i in ids:
            if i not in got:
                raise UsageError(f"id {i} not found in {ds.table}")
    return got


def _within(ds, vec, lo, hi) -> list:
    """Hits with lo <= distance <= hi (inclusive), nearest first. Widens the search until a hit beyond
    hi shows up, up to the Milvus limit of 16,384 hits."""
    limit = config.RADIUS_MAX_HITS
    start = min(limit, 128)
    while True:
        hits = search(ds, vec, start)
        if start >= limit or len(hits) < start or hits[-1][1] > hi:
            break
        start = min(limit, start * 4)
    lo = lo if lo > 0 else -1.0  # float error can give an identical vector a distance of -1e-8
    return [h for h in hits if lo <= h[1] <= hi]


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def _fmt_vec(v) -> str:
    return ",".join(f"{x:.8g}" for x in v)


def _vectors_of(ds, ids) -> list:
    """Output lines (comma-separated vectors) for the ids, in the order given."""
    got = _fetch(ds, ids)
    return [_fmt_vec(got[i]) for i in ids]


# ---------------------------------------------------------------- queries
TIE_TOL = 1e-5  # baseline: a different id counts if its distance equals the true one of the same rank within 1e-5


def q1(ds, test_path, gt_path, k=None):
    """Recall@k of every query of test_path against the ground truth (exact search, so 1.0 is expected).
    Queries whose ground truth has no distances at all (zero vectors, cosine undefined) are skipped.
    A returned id is correct if it is a true neighbor, or (ties) its distance equals the distance of the
    true neighbor of the same rank within TIE_TOL (not applied where the ground truth has no distance)."""
    k = k or ds.max_k
    queries = [v for _, v in common.iter_vectors(test_path)]
    truth = common.read_ground_truth_pairs(gt_path, len(queries))
    if len(truth) != len(queries):
        raise UsageError(f"{len(queries)} test queries but ground truth for {len(truth)}")
    total, checked = 0.0, 0
    for q, t in zip(queries, truth):
        t = t[:k]
        if all(d is None for _, d in t):  # undefined (e.g. a zero vector in nytimes): no true distances, skipped
            continue
        true_ids = {i for i, _ in t}
        ok = sum(1 for r, (i, d) in enumerate(search(ds, q, k))
                 if i in true_ids or (t[r][1] is not None and abs(d - t[r][1]) <= TIE_TOL))
        total += ok / k
        checked += 1
    if not checked:
        raise UsageError("the ground truth has no defined query")
    return [f"{total / checked:.6f}"]


def q2(ds, vec, k):
    return _vectors_of(ds, [i for i, _ in search(ds, vec, k)])


def q3(ds, vecs, ks):
    """k nearest of each vector; ks is one k for all vectors or a list with one k per vector."""
    if isinstance(ks, int):
        ks = [ks] * len(vecs)
    elif len(ks) == 1:
        ks = list(ks) * len(vecs)
    if len(ks) != len(vecs):
        raise UsageError(f"{len(vecs)} vectors but {len(ks)} values of k")
    out = []
    for v, k in zip(vecs, ks):
        out += q2(ds, v, k)
    return out


def q4(ds, vecs, k):
    """k nearest of the whole set: smallest distance to any member, each vector counted once."""
    best = {}
    for v in vecs:
        for i, d in search(ds, v, k):
            best[i] = min(d, best.get(i, 9.0))
    top = sorted(best.items(), key=lambda x: (x[1], x[0]))[:k]
    return _vectors_of(ds, [i for i, _ in top])


def q5(ds, vec, radius):
    return _vectors_of(ds, [i for i, _ in _within(ds, vec, 0.0, radius)])


def q6(ds, vecs, radius):
    """First line: the number of vectors within the radius of each input, comma separated; then those vectors."""
    found = [[i for i, _ in _within(ds, v, 0.0, radius)] for v in vecs]
    out = [",".join(str(len(f)) for f in found)]
    for f in found:
        out += _vectors_of(ds, f)
    return out


def q7(ds, vec, r_min, r_max):
    return _vectors_of(ds, [i for i, _ in _within(ds, vec, r_min, r_max)])


def q8(ds, vecs, radius):
    """One line per input: mean,median,stddev,variance (population) of the distances inside the sphere."""
    out = []
    for v in vecs:
        x = np.asarray([d for _, d in _within(ds, v, 0.0, radius)], dtype=np.float64)
        out.append("nan,nan,nan,nan" if len(x) == 0 else
                   f"{x.mean():.6f},{np.median(x):.6f},{x.std():.6f},{x.var():.6f}")
    return out


def q9(ds, vecs):
    """The stored vector nearest to the midpoint of the two vectors (unit(unit(a) + unit(b)))."""
    a, b = vecs
    return q2(ds, _unit(_unit(a) + _unit(b)), 1)


def q10(ds, id_from, id_to):
    c = _loaded(ds)
    rows = {}
    step = config.RADIUS_MAX_HITS
    for lo in range(id_from, id_to + 1, step):
        hi = min(id_to + 1, lo + step)
        for r in c.query(ds.table, filter=f"id >= {lo} and id < {hi}", output_fields=["id", "vector"], limit=hi - lo):
            rows[int(r["id"])] = r["vector"]
    return [_fmt_vec(rows[i]) for i in sorted(rows)]


def q11(ds, k, vec, m):
    """Reverse kNN: among the m nearest stored vectors x of the input V, those that have V among their k
    nearest neighbors (fewer than k other stored vectors are closer to x than V; a tie with the k-th
    counts as in). A larger m finds more. Nearest to V first."""
    cands = search(ds, vec, m)
    vecs = _fetch(ds, [i for i, _ in cands])
    keep = []
    for i, d_xv in cands:
        others = [d for j, d in search(ds, vecs[i], k + 1) if j != i][:k]
        if len(others) < k or others[k - 1] >= d_xv:
            keep.append(i)
    return _vectors_of(ds, keep)


def q12(ds, vecs, k):
    """Outlier: the input vector with the largest distance to its k-th nearest stored vector
    (stored as is: an identical stored vector is the 1st neighbor). Ties: first in the file."""
    best, best_d = 0, -1.0
    for n, v in enumerate(vecs):
        hits = search(ds, v, k)
        if len(hits) < k:
            raise UsageError(f"the collection has fewer than k={k} vectors")
        if hits[k - 1][1] > best_d:
            best, best_d = n, hits[k - 1][1]
    return [_fmt_vec(np.asarray(vecs[best], dtype=np.float32))]


QUERIES = {1: q1, 2: q2, 3: q3, 4: q4, 5: q5, 6: q6, 7: q7, 8: q8, 9: q9, 10: q10, 11: q11, 12: q12}


def op_clean(ds=None):
    """Drop the collection (whatever dataset it holds)."""
    _ready.discard(config.TABLE)
    c = server()
    dropped = c.has_collection(config.TABLE)
    if dropped:
        c.drop_collection(config.TABLE)
    return {"table": config.TABLE, "dropped": dropped}


def op_goal(ds, goal, params):
    if goal not in QUERIES:
        raise UsageError(f"unknown query {goal}")
    t0 = time.perf_counter()
    lines = QUERIES[goal](ds, *params)
    return {"lines": lines, "db_ms": (time.perf_counter() - t0) * 1000.0}
