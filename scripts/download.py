"""Download the ADB dataset folders (train/test/ground-truth CSVs) into DATA_DIR."""

import csv
import hashlib
import os
import sys
import time
import urllib.error
import urllib.request

import config

CHUNK = 1 << 20
RETRIES = 5
FILES = ("train.csv", "test.csv", "ground_truth.csv")
HEADERS = {
    "train.csv": ["id", "vector"],
    "test.csv": ["id", "vector"],
    "ground_truth.csv": ["query_id", "rank", "neighbor_id", "distance"],
}


def _fmt(n: int) -> str:
    return f"{n / 1e6:,.0f} MB"


def _fetch_once(url: str, part: str, total: int | None, last: list) -> None:
    have = os.path.getsize(part) if os.path.exists(part) else 0
    req = urllib.request.Request(url, headers={"User-Agent": "milvus-project-download"})

    if have:
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req, timeout=60) as r:
        status = getattr(r, "status", 200)
        if have and status != 206:
            have = 0
        mode = "ab" if have else "wb"
        if have:
            print(f"  resuming at {_fmt(have)}", flush=True)
        with open(part, mode) as f:
            while True:
                b = r.read(CHUNK)
                if not b:
                    break
                f.write(b)
                have += len(b)
                if time.time() - last[0] >= 15:
                    last[0] = time.time()
                    pct = f" ({100 * have / total:.0f}%)" if total else ""
                    print(f"  {_fmt(have)}{pct}", flush=True)
    if total is not None and have != total:
        raise IOError(f"incomplete download: {have} of {total} bytes")


def fetch(url: str, dest: str, total: int | None = None) -> None:
    """Stream url to dest via dest+'.part' (resumable), rename when complete."""

    part = dest + ".part"
    last = [time.time()]
    for attempt in range(1, RETRIES + 1):
        try:
            _fetch_once(url, part, total, last)
            break
        except urllib.error.HTTPError as e:
            if e.code == 416 and os.path.exists(part):
                if total is None or os.path.getsize(part) == total:
                    break
                os.remove(part)
            elif attempt == RETRIES or e.code in (401, 403, 404):
                raise
        except (urllib.error.URLError, IOError, OSError) as e:
            if attempt == RETRIES:
                raise
            print(f"  retry {attempt}/{RETRIES} after error: {e}", flush=True)
            time.sleep(2 * attempt)
    if not os.path.exists(part):
        raise IOError(f"download of {url} failed: no data received")
    os.replace(part, dest)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def gt_rows_ok(path: str, ds: config.Dataset) -> bool:
    """ground_truth.csv must hold queries x gt_k neighbor rows (plus the header)."""
    with open(path, "rb") as f:
        return sum(1 for _ in f) - 1 == ds.queries * ds.gt_k


def expected_bytes(ds: config.Dataset, filename: str) -> int:
    return {"train.csv": ds.train_bytes, "test.csv": ds.test_bytes,
            "ground_truth.csv": ds.gt_bytes}[filename]


def validate_csv(path: str, filename: str) -> None:
    """Assert the CSV's header row matches what the benchmark expects."""
    with open(path, newline="") as f:
        header = next(csv.reader(f))
    want = HEADERS[filename]
    assert header == want, f"{filename} header {header} != {want}"


def ensure_file(ds: config.Dataset, filename: str) -> None:
    """Fetch one file. train/test are verified by byte size. The ground truth has been re-uploaded
    with a different size than the manifest says (ccnews), so it is verified by its row count
    (queries x neighbors) and header instead."""
    os.makedirs(ds.dir, exist_ok=True)
    path = ds.path(filename)
    total = expected_bytes(ds, filename)
    by_rows = filename == "ground_truth.csv"
    print(f"[{ds.name}/{filename}] -> {path}", flush=True)

    def complete(p):
        return os.path.exists(p) and (os.path.getsize(p) == total or (by_rows and gt_rows_ok(p, ds)))

    if not complete(path):
        if os.path.exists(path):
            os.remove(path)
        print(f"  downloading {ds.url(filename)} ({_fmt(total)})", flush=True)
        fetch(ds.url(filename), path, None if by_rows else total)
        if not complete(path):
            bad = path + ".bad"
            os.replace(path, bad)
            sys.exit(f"[{ds.name}/{filename}] SIZE MISMATCH: got {os.path.getsize(bad)}, expected {total}"
                     f"{f' bytes or {ds.queries * ds.gt_k} rows' if by_rows else ''} (kept as {bad})")
    got = os.path.getsize(path)
    note = "" if got == total else f" (manifest says {total}; row count {ds.queries * ds.gt_k} verified)"
    print(f"  size: {got} bytes{note}")
    print(f"  sha256: {sha256(path)}", flush=True)
    validate_csv(path, filename)
    print("  OK", flush=True)


def ensure(ds: config.Dataset) -> None:
    for filename in FILES:
        ensure_file(ds, filename)


def main(argv: list[str]) -> None:
    names = argv or [config.default_dataset()]
    if "all" in names:
        datasets = list(config.DATASETS.values())
    else:
        try:
            datasets = [config.get_dataset(n) for n in names]
        except KeyError as e:
            sys.exit(str(e))
    for ds in datasets:
        try:
            ensure(ds)
        except AssertionError as e:
            sys.exit(f"[{ds.name}] VALIDATION FAILED: {e}")


if __name__ == "__main__":
    main(sys.argv[1:])
