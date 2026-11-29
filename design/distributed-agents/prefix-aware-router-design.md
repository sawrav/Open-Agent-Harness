# Design Document: Prefix-Aware Router for Distributed vLLM Cluster

**Document ID:** OAH-DESIGN-002
**Status:** DRAFT
**Owner:** Distributed Systems
**Related:** RFC-2026-OAH-001 §9.2

## 1. Problem

Round-robin load balancing across vLLM nodes destroys Radix Tree prefix cache locality. Agent Turn 1 lands on Node A, caches 5k token prefix; Turn 2 lands on Node B, cache miss → full prefill.

## 2. Goal

Maintain >80% distributed cache hit rate by routing requests with identical canonical prefixes to the same vLLM instance.

## 3. Hashing Strategy

Compute 64-bit hash over canonical prefix:
hash = xxHash64( Header ∥ T_sorted ∥ S_global )

Routing key = hash % num_nodes with consistent hashing ring for elasticity.

## 4. Components

* Router Service: stateless FastAPI, holds ring membership
* Health Checker: probes /health on each vLLM node
* Cache Affinity Table: in-memory map hash→node, TTL 10 min

## 5. Request Flow

1. Ingress request
2. Extract canonical prefix from gateway-normalized request
3. Compute hash
4. Lookup/assign node via consistent hash
5. Proxy via HTTP streaming to target node
6. Return SSE stream to client

## 6. Rebalancing

On node add/remove:
* Only keys on moved nodes are affected
* Warm-up: pre-seed new node with top N prefix hashes via replay

## 7. Disaggregated Prefill/Decode Integration

Router has two routing modes:
* Prefix-affinity mode for normal requests
* Burst mode: if input tokens > 8000, route prefill to Prefill Node, then hand off KV to Decode Node via RDMA

## 8. Failure Handling

* Node unhealthy → evacuate keys to replicas
* Timeout → retry on secondary replica with same hash
* Circuit breaker after 3 failures

## 9. Metrics

* router_routing_decisions_total
* router_cache_affinity_hits
* router_node_latency_seconds
* router_prefix_skew_heatmap

## 10. Success Criteria

* Distributed prefix cache hit rate >= 80%
* Zero client changes
* <5ms routing overhead p99

## 11. Open Questions

* Cross-region prefix replication cost
* Hash collision handling – use 128-bit for safety
