import json
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import config
import dbops


_lock = threading.Lock()


def dispatch(op: str, req: dict) -> dict:
    if op == "health":
        return {"ok": True}
    if op == "info":
        return dbops.op_info()
    if op == "loaded":
        return dbops.op_loaded()
    if op == "clean":
        return dbops.op_clean()
    if req.get("dataset"):
        ds = config.get_dataset(req["dataset"])
    else:
        ds = dbops.loaded_dataset()
        if ds is None:
            raise dbops.UsageError("nothing is loaded; run `db load <dataset>` first")
    if op == "schema":
        return dbops.op_schema(ds)
    if op == "load":
        return dbops.op_load(ds)
    if op == "index":
        return dbops.op_index(ds)
    if op == "check":
        return dbops.op_check(ds)
    if op == "size":
        return dbops.op_size(ds)
    if op == "mem":
        return dbops.op_mem(ds, req["action"], req.get("label", "default"))
    if op == "goal":
        return dbops.op_goal(ds, int(req["goal"]), req["params"])
    raise dbops.UsageError(f"unknown operation {op!r}")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    wbufsize = -1

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        status, out = 200, {}
        try:
            op, req = self.path.strip("/"), json.loads(self.rfile.read(n) or b"{}")
            if op == "health":
                out = {"ok": True}
            else:
                with _lock:
                    out = dispatch(op, req)
        except (dbops.UsageError, KeyError) as e:
            status, out = 400, {"error": str(e), "kind": "usage"}
        except Exception as e:
            traceback.print_exc()
            status, out = 500, {"error": f"{type(e).__name__}: {e}", "kind": "runtime"}
        body = json.dumps(out).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def log_message(self, *a):
        pass


def main():
    print(f"db server on :{config.SERVER_PORT}, milvus at {config.MILVUS_URI}, data dir {config.DB_DIR}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", config.SERVER_PORT), Handler).serve_forever()


if __name__ == "__main__":
    sys.exit(main())
