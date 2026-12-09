"""
Disaggregated metrics for Prefill/Decode.

Exports Prometheus metrics for observability.
"""

from prometheus_client import Counter, Histogram, Gauge, start_http_server


PREFILL_TOKENS = Counter(
    "prefill_tokens_total", "Total prefill tokens processed"
)
DECODE_ITL = Histogram("decode_itl_seconds", "Inter-token latency for decode")
KV_TRANSFER_BYTES = Counter(
    "kv_transfer_bytes_total", "Bytes transferred for KV"
)
HANDOFF_LATENCY = Histogram(
    "handoff_latency_seconds", "Prefill to decode handoff latency"
)
GPU_CACHE_USAGE = Gauge("gpu_cache_usage_factor", "GPU KV cache usage factor")
PREFIX_CACHE_HIT = Gauge("prefix_cache_hit_rate", "Prefix cache hit rate")


def start_metrics(port=8003):
    start_http_server(port)


def record_prefill(tokens: int):
    PREFILL_TOKENS.inc(tokens)


def record_decode_itl(seconds: float):
    DECODE_ITL.observe(seconds)


def record_kv_transfer(bytes_: int):
    KV_TRANSFER_BYTES.inc(bytes_)


def record_handoff(seconds: float):
    HANDOFF_LATENCY.observe(seconds)
