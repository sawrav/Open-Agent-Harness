"""
gateway/metrics.py
Prometheus metrics for harness gateway.
"""

from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    start_http_server,
)

REQUESTS_TOTAL = Counter(
    "gateway_requests_total",
    "Total requests",
    ["framework"],
)
TTFT_SECONDS = Histogram("gateway_ttft_seconds", "Time to first token")
CACHE_HITS = Counter("gateway_cache_hits_total", "Prefix cache hits")
TOKEN_BUDGET_EXCEEDED = Counter(
    "gateway_token_budget_exceeded_total",
    "Token budget exceeded",
)
COMPACTION_EVENTS = Counter(
    "gateway_compaction_events_total",
    "Compaction events",
)
ACTIVE_REQUESTS = Gauge("gateway_active_requests", "Active requests")


def start_metrics(port=8002):
    start_http_server(port)
