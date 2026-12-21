"""Shared helpers: CSV dataset access, wrapper-server HTTP client, result CSV appending, env info."""

import csv
import datetime
import http.client
import json
import os
import platform
import socket
import urllib.parse

import config


def parse_vector(cell: str) -> list:
    """Parse a '[v1,v2,...]' text vector cell (train.csv/test.csv) into a list of floats."""
    return [float(x) for x in cell.strip("[]").split(",")]


def iter_vectors(path: str, limit: int = None):
    """Yield (id, vector) pairs from a train.csv/test.csv file, in file order."""
    with open(path, newline="") as f:
        r = csv.reader(f)
        next(r)   # header: id,vector
        for n, row in enumerate(r):
            if limit is not None and n >= limit:
                return
            yield int(row[0]), parse_vector(row[1])


def read_ground_truth_pairs(path: str, n_queries: int = None) -> list:
    """Read ground_truth.csv (query_id,rank,neighbor_id,distance) into a list indexed by query_id"""
    by_query: dict = {}
    with open(path, newline="") as f:
        r = csv.reader(f)
        next(r)
        for qid, rank, nid, dist in r:
            qid = int(qid)
            if n_queries is None or qid < n_queries:
                by_query.setdefault(qid, []).append((int(rank), int(nid), float(dist) if dist else None))
    return [[(nid, d) for _, nid, d in sorted(by_query[q])] for q in sorted(by_query)]


def read_ground_truth(path: str, n_queries: int = None) -> list:
    """Like read_ground_truth_pairs, only the neighbor ids."""
    return [[nid for nid, _ in q] for q in read_ground_truth_pairs(path, n_queries)]


class ServerError(Exception):
    def __init__(self, msg, usage=False):
        super().__init__(msg)
        self.usage = usage


class Server:
    """Keep-alive JSON client for the wrapper server in the db container."""

    def __init__(self, url: str = None):
        u = urllib.parse.urlparse(url or config.DB_URL)
        self.host, self.port = u.hostname, u.port or 80
        self.conn = None

    def call(self, op: str, payload: dict = None, timeout: float = 24 * 3600) -> dict:
        body = json.dumps(payload or {}).encode()
        for attempt in (0, 1):
            try:
                if self.conn is None:
                    self.conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
                    self.conn.connect()
                    self.conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self.conn.request("POST", f"/{op}", body, {"Content-Type": "application/json"})
                resp = self.conn.getresponse()
                data = json.loads(resp.read())
                break
            except (http.client.HTTPException, ConnectionError, OSError) as e:
                self.conn = None
                if attempt:
                    raise ServerError(f"cannot reach db server at {self.host}:{self.port}: {e}")
        if resp.status != 200:
            raise ServerError(data.get("error", f"HTTP {resp.status}"), data.get("kind") == "usage")
        return data


def env_info() -> dict:
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {
        "cpu": os.environ.get("BENCH_CPU") or cpu,
        "cores": os.environ.get("DB_CORES", "4"),
        "ram_gb": os.environ.get("DB_RAM_GB", "12"),
        "date": datetime.date.today().isoformat(),
    }


def append_csv(filename: str, cols: list, row: dict) -> None:
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    path = os.path.join(config.RESULTS_DIR, filename)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({c: row.get(c, "") for c in cols})
