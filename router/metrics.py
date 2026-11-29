"""
router/metrics.py
Prometheus metrics for prefix router.
"""

from prometheus_client import Counter, Histogram, start_http_server

ROUTING_TOTAL = Counter(
    "router_routing_decisions_total",
    "Routing decisions",
    ["node"],
)
AFFINITY_HITS = Counter("router_affinity_hits_total", "Affinity hits")
LATENCY = Histogram("router_node_latency_seconds", "Node latency")


def start_metrics(port=8003):
    start_http_server(port)
