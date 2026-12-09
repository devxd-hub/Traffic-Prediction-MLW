"""Lightweight In-Process Operational Monitoring & Latency Metrics (C49)."""

from __future__ import annotations

from datetime import datetime, timezone
import threading
import time
from typing import Any, Dict


class OperationalMetrics:
    """Thread-safe request, error, and latency collector avoiding any PII or secrets."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started_monotonic = time.monotonic()
        self.started_at_utc = datetime.now(timezone.utc).isoformat()
        self._total_requests = 0
        self._requests_2xx = 0
        self._requests_4xx = 0
        self._requests_5xx = 0
        self._latency_sum_ms = 0.0
        self._max_latency_ms = 0.0
        self._by_route: Dict[str, Dict[str, Any]] = {}

    def record(self, *, method: str, path: str, status_code: int, duration_ms: float) -> None:
        route_key = f"{method.upper()} {path}"
        lat = max(0.0, float(duration_ms))
        with self._lock:
            self._total_requests += 1
            if 200 <= status_code < 300:
                self._requests_2xx += 1
            elif 400 <= status_code < 500:
                self._requests_4xx += 1
            elif status_code >= 500:
                self._requests_5xx += 1

            self._latency_sum_ms += lat
            if lat > self._max_latency_ms:
                self._max_latency_ms = lat

            entry = self._by_route.get(route_key)
            if entry is None:
                entry = {"count": 0, "errors": 0, "latency_sum_ms": 0.0, "max_latency_ms": 0.0}
                self._by_route[route_key] = entry
            entry["count"] += 1
            if status_code >= 400:
                entry["errors"] += 1
            entry["latency_sum_ms"] += lat
            if lat > entry["max_latency_ms"]:
                entry["max_latency_ms"] = lat

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            avg_ms = (
                round(self._latency_sum_ms / self._total_requests, 3)
                if self._total_requests > 0
                else 0.0
            )
            routes = {
                k: {
                    "count": v["count"],
                    "errors": v["errors"],
                    "avg_latency_ms": round(v["latency_sum_ms"] / v["count"], 3),
                    "max_latency_ms": round(v["max_latency_ms"], 3),
                }
                for k, v in self._by_route.items()
            }
            return {
                "started_at_utc": self.started_at_utc,
                "uptime_seconds": round(max(0.0, time.monotonic() - self._started_monotonic), 2),
                "total_requests": self._total_requests,
                "requests_2xx": self._requests_2xx,
                "requests_4xx": self._requests_4xx,
                "requests_5xx": self._requests_5xx,
                "avg_latency_ms": avg_ms,
                "max_latency_ms": round(self._max_latency_ms, 3),
                "routes": routes,
            }
