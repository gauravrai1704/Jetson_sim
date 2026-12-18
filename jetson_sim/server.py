"""Mock *central AI server* ingest + the web UI host (stdlib only).

POST /api/events   JSON event or list of events (validated against the edge contract)
GET  /api/events   ?limit=N  most recent events
GET  /api/stats    counters: events by type/severity/source, bytes received, raw-equivalent bytes
GET  /            static files from web/ (calculator + live feed)
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import Counter, deque
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from .events import validate

WEB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web")


class Store:
    def __init__(self, maxlen=2000, log_path=None):
        self.events = deque(maxlen=maxlen)
        self.lock = threading.Lock()
        self.by_type, self.by_sev, self.by_src = Counter(), Counter(), Counter()
        self.bytes_in = 0
        self.rejected = 0
        self.raw_equiv = 0
        self.devices = {}
        self.started = time.time()
        self.log_path = log_path

    def add(self, evs, nbytes):
        ok = []
        for e in evs:
            if validate(e):
                self.rejected += 1
                continue
            ok.append(e)
        with self.lock:
            self.bytes_in += nbytes
            for e in ok:
                self.events.append(e)
                self.by_type[e["type"]] += 1
                self.by_sev[e["severity"]] += 1
                self.by_src[e["source"]] += 1
                if e["type"] == "heartbeat":
                    self.raw_equiv += int(e.get("evidence", {}).get("raw_bytes_since_last", 0))
                    self.devices[e["device_id"]] = e.get("evidence", {})
        if self.log_path and ok:
            with open(self.log_path, "a") as f:
                for e in ok:
                    f.write(json.dumps(e) + "\n")
        return len(ok)

    def stats(self):
        with self.lock:
            return {"events": sum(self.by_src.values()), "by_type": dict(self.by_type), "by_severity": dict(self.by_sev),
                    "by_source": dict(self.by_src), "bytes_in": self.bytes_in, "raw_equiv_bytes": self.raw_equiv,
                    "rejected": self.rejected, "uptime_s": round(time.time() - self.started, 1), "devices": self.devices}


def make_handler(store: Store):
    class H(SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=WEB_DIR, **k)

        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(b)

        def do_POST(self):
            if self.path != "/api/events":
                return self._json({"error": "not found"}, 404)
            n = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(n)
            try:
                data = json.loads(raw)
            except ValueError:
                return self._json({"error": "bad json"}, 400)
            evs = data if isinstance(data, list) else [data]
            accepted = store.add(evs, n)
            self._json({"accepted": accepted, "rejected": len(evs) - accepted}, 200 if accepted == len(evs) else 207)

        def do_GET(self):
            if self.path.startswith("/api/stats"):
                return self._json(store.stats())
            if self.path.startswith("/api/events"):
                lim = 50
                if "limit=" in self.path:
                    try:
                        lim = int(self.path.split("limit=")[1].split("&")[0])
                    except ValueError:
                        pass
                with store.lock:
                    evs = list(store.events)[-lim:]
                return self._json(evs[::-1])
            return super().do_GET()

    return H


def serve(host="127.0.0.1", port=8765, log_path=None, background=False):
    store = Store(log_path=log_path)
    httpd = ThreadingHTTPServer((host, port), make_handler(store))
    httpd.daemon_threads = True
    if background:
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        return httpd, store
    print(f"central ingest + UI on http://{host}:{port}/  (Ctrl-C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    return httpd, store
