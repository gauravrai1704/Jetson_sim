"""Edge -> central server uplink with bounded store-and-forward for link outages."""
from __future__ import annotations

import json
import urllib.request
from collections import deque

from .events import SEVERITIES, size_bytes


class StoreAndForward:
    """Bounded FIFO. When full, evicts the *least severe, oldest* event first, so a long
    outage never loses a critical alarm to a flood of low-priority ones."""

    def __init__(self, max_items: int = 10_000, max_bytes: int = 8 * 1024 * 1024):
        self.q: deque = deque()
        self.max_items, self.max_bytes, self.bytes = max_items, max_bytes, 0
        self.evicted = 0

    def __len__(self):
        return len(self.q)

    def push(self, ev: dict):
        b = size_bytes(ev)
        self.q.append((ev, b))
        self.bytes += b
        while len(self.q) > self.max_items or self.bytes > self.max_bytes:
            rank = lambda i: (SEVERITIES.index(self.q[i][0]["severity"]), i)  # noqa: E731
            victim = min(range(len(self.q)), key=rank)
            _, vb = self.q[victim]
            del self.q[victim]
            self.bytes -= vb
            self.evicted += 1

    def drain(self, send, batch: int = 50) -> int:
        """send(list[event]) -> bool. Stops at first failure, keeping order. Returns #sent."""
        sent = 0
        while self.q:
            chunk = [self.q[i][0] for i in range(min(batch, len(self.q)))]
            if not send(chunk):
                break
            for _ in chunk:
                _, b = self.q.popleft()
                self.bytes -= b
            sent += len(chunk)
        return sent


class HttpUplink:
    def __init__(self, url: str, timeout: float = 2.0):
        self.url, self.timeout = url.rstrip("/") + "/api/events", timeout
        self.buffer = StoreAndForward()
        self.bytes_sent = 0
        self.online = True  # can be forced False to simulate an outage

    def _post(self, events) -> bool:
        if not self.online:
            return False
        body = json.dumps(events, separators=(",", ":")).encode()
        req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                ok = 200 <= r.status < 300
        except OSError:
            return False
        if ok:
            self.bytes_sent += len(body)
        return ok

    def send(self, events):
        for e in events:
            self.buffer.push(e)
        return self.buffer.drain(self._post)
