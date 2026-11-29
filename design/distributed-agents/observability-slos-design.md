# Design Document: Observability & SLOs for Distributed Agent Harness

**Document ID:** OAH-DESIGN-007
**Status:** DRAFT
**Owner:** SRE
**Related:** RFC-2026-OAH-001 §10

## 1. SLO Targets

* Prefix cache hit rate >= 80% distributed, >=85% single node
* TTFT cached <= 300ms, uncached <= 2.0s
* ITL <= 25ms p95
* GPU cache usage factor 0.65-0.85
* Requests waiting <=5

## 2. vLLM Metrics

Scrape /metrics:
* vllm:gpu_cache_usage_factor
* vllm:prefix_cache_hit_rate
* vllm:time_to_first_token_seconds
* vllm:time_per_output_token_seconds
* vllm:num_requests_waiting

## 3. Gateway Metrics

* gateway_requests_total
* gateway_ttft_seconds histogram
* gateway_cache_hit_total
* gateway_token_budget_exceeded_total
* gateway_compaction_events_total

## 4. Router Metrics

* router_routing_decisions_total
* router_affinity_hits
* router_node_latency_seconds
* router_prefix_skew

## 5. Alerting

* gpu_cache_usage_factor >0.95 → scale up
* prefix_cache_hit_rate <0.75 → investigate canonicalization
* itl_seconds >0.045 → prefill contention
* num_requests_waiting >5 for 2min → add capacity

## 6. Dashboards

Grafana panels:
* Cache hit rate by framework
* TTFT/ITL heatmap
* GPU memory per device
* Request latency by prefix hash

## 7. Logging

Structured JSON logs with trace_id propagated from agent → gateway → vLLM

## 8. Success Criteria

* 99.9% of requests meet TTFT/ITL SLOs
* Alerts fire before user impact
* Dashboards provide root cause in <5 min
