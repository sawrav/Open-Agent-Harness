# Observability Dashboard Design

## Prometheus Alerts
- HighTokenBudgetExceeded
- HighTTFT
- LowPrefixCacheHitRate
- HighRequestsWaiting

## Grafana Dashboard
Panels for TTFT 95th, Prefix Cache Hit Rate, Requests Waiting, Token Budget Exceeded.

## Benchmark
benchmarks/benchmark_prefix_cache.py measures latency and cache effects.
