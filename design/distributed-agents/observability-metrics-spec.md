# Observability Metrics Specification

## Gateway Metrics
- gateway_requests_total{framework}
- gateway_ttft_seconds histogram
- gateway_cache_hits_total
- gateway_token_budget_exceeded_total
- gateway_compaction_events_total
- gateway_active_requests gauge

## Router Metrics
- router_routing_decisions_total{node}
- router_affinity_hits_total
- router_node_latency_seconds histogram

## vLLM Metrics
- vllm:gpu_cache_usage_factor
- vllm:prefix_cache_hit_rate
- vllm:time_to_first_token_seconds
- vllm:time_per_output_token_seconds
- vllm:num_requests_waiting

## Alerts
- gpu_cache_usage_factor > 0.95
- prefix_cache_hit_rate < 0.75
- itl_seconds > 0.045
- num_requests_waiting > 5 for 2m
