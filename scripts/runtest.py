"""`db test <dataset>`: load -> every query of the test plan once -> clean, each step measured.

Measures per step (one CSV row each):
  time_ms      client clock around the step only (no connecting, no reading of input files)
  cpu_ms       CPU time (user + system, all cores) used by the processes of the database container
               during the step, read from /proc through the shared pid namespace
  cores        cpu_ms / time_ms, the average number of busy cores
  ram_peak_mb  peak of the summed RSS of the database container's processes (private memory plus the
               mapped data), sampled every 100 ms; memory already released is not counted
  throughput   query vectors per second (Q1: all test vectors, a set file: its vectors, else 1);
               rows per second for load; empty for clean
Query results are not printed. Only the summary and the path of the CSV file are.
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime, timezone

import common
import config

PLAN_FILE = "test_plan.txt"
LABEL = "test"
FIELDS = ["timestamp", "dataset", "step", "query", "params",
          "time_ms", "cpu_ms", "cores", "ram_peak_mb", "throughput", "status"]
SET_QUERIES = (3, 4, 6, 8, 12)


def read_plan(path, ds, parse_args):
    """[(query, raw parameter tokens, parsed params)]. Every line is validated before anything is loaded."""
    if not os.path.isfile(path):
        raise SystemExit(f"error: no test plan {path} (one `db exec` parameter line per query)")
    base = os.path.dirname(os.path.abspath(path))
    steps = []
    with open(path) as f:
        for no, line in enumerate(f, 1):
            tokens = line.split("#", 1)[0].split()
            if not tokens:
                continue
            tokens[0] = tokens[0].lstrip("qQ")
            args = [os.path.join(base, t) if os.path.isfile(os.path.join(base, t)) else t for t in tokens]
            try:
                q, params = parse_args(args, ds)
            except Exception as e:  # UsageError
                raise SystemExit(f"error: {path}:{no}: {e}")
            steps.append((q, tokens[1:], params))
    if not steps:
        raise SystemExit(f"error: {path} lists no queries")
    return steps


def vectors_of(q, params, ds):
    if q == 1:
        return ds.queries
    if q in SET_QUERIES:
        return len(params[0])
    return 1


def measure(srv, ds, step):
    """(result or exception, measures) of step(), timed on the client clock."""
    srv.call("mem", {"dataset": ds.name, "action": "start", "label": LABEL})
    err = None
    result = None
    t0 = time.perf_counter()
    try:
        result = step()
    except Exception as e:  # noqa: BLE001 - recorded as the step's status
        err = e
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    end = srv.call("mem", {"dataset": ds.name, "action": "stop", "label": LABEL})
    m = {"time_ms": round(elapsed_ms, 3), "cpu_ms": end["cpu_ms"],
         "cores": round(end["cpu_ms"] / elapsed_ms, 2) if elapsed_ms else None,
         "ram_peak_mb": end["peak_mem_mb"], "throughput": None}
    return result, err, m


def run(ds, plan, parse_args):
    steps = read_plan(plan, ds, parse_args)
    srv = common.Server()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_csv = os.path.join(config.RESULTS_DIR, f"test_{ds.slug}_{run_id}.csv")
    base = {"timestamp": run_id, "dataset": ds.name, "query": "", "params": ""}
    records = []

    def build():
        srv.call("schema", {"dataset": ds.name})
        rows = srv.call("load", {"dataset": ds.name})["rows"]
        srv.call("index", {"dataset": ds.name})
        return rows

    rows, err, m = measure(srv, ds, build)
    status = "ok"
    if err:
        status = f"error: {err}".splitlines()[0]
    else:
        m["throughput"] = round(rows / (m["time_ms"] / 1000), 1)
        fails = srv.call("check", {"dataset": ds.name})["fails"]  # not measured
        if fails:
            status = "check failed: " + "; ".join(fails)
    records.append(dict(base, step="load", status=status, **m))

    if not err:
        for q, tokens, params in steps:
            res, err, m = measure(srv, ds, lambda: srv.call("goal", {"dataset": ds.name, "goal": q, "params": params}))
            status = f"error: {err}".splitlines()[0] if err else "ok"
            if err is None:
                m["throughput"] = round(vectors_of(q, params, ds) / (m["time_ms"] / 1000), 1)
                if q == 1 and float(res["lines"][0]) < 1 - 1e-6:
                    status = f"recall {res['lines'][0]}"
            records.append(dict(base, step="exec", query=q, params=" ".join(tokens), status=status, **m))

    _, err, m = measure(srv, ds, lambda: srv.call("clean"))
    records.append(dict(base, step="clean", status=f"error: {err}".splitlines()[0] if err else "ok", **m))

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(records)
    summary(ds, records)
    print(f"Results: results/{os.path.basename(out_csv)}")
    return 1 if any(r["status"] != "ok" for r in records) else 0


def _f(v, digits=1):
    return "-" if v is None or v == "" else f"{v:.{digits}f}"


def summary(ds, records):
    print(f"db test {ds.name}")
    print(f"{'step':<7}{'time ms':>12}{'CPU ms':>12}{'cores':>7}{'RAM MB':>10}{'thr 1/s':>11}  params")
    for r in records:
        label = f"Q{r['query']}" if r["step"] == "exec" else r["step"]
        note = r["params"] + ("" if r["status"] == "ok" else f"  [{r['status']}]")
        print(f"{label:<7}{_f(r['time_ms'], 2):>12}{_f(r['cpu_ms']):>12}{_f(r['cores'], 2):>7}"
              f"{_f(r['ram_peak_mb']):>10}{_f(r['throughput']):>11}  {note}")


def main(argv):
    from db import parse_args
    p = argparse.ArgumentParser(prog="db test", description="load -> test plan queries -> clean, measured")
    p.add_argument("dataset", help="cohere, nytimes, ccnews or glove")
    p.add_argument("--plan", help=f"test plan file (default: <dataset folder>/{PLAN_FILE})")
    a = p.parse_args(argv)
    try:
        ds = config.resolve_dataset(a.dataset)
    except KeyError as e:
        sys.exit(f"error: {e.args[0]}")
    return run(ds, a.plan or ds.path(PLAN_FILE), parse_args)
