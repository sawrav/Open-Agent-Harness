# Design Document: Disaggregated Prefill & Decode for Agentic Workloads

**Document ID:** OAH-DESIGN-003
**Status:** DRAFT
**Owner:** Inference Platform
**Related:** RFC-2026-OAH-001 §9.2.2

## 1. Motivation

Agentic loops alternate between:
* Massive input prefills: 10k-15k token tool outputs
* Short decode bursts: 1 token per step for reasoning

Co-located prefill+decode causes TTFT starvation: large prefill monopolizes GPU, freezes output streaming for other agents.

## 2. Architecture

Two specialized node types:

**Prefill Nodes**
* Compute dense, high FLOPS
* Large batch token capacity
* Process input chunks via Chunked Prefill
* Write KV blocks to shared KV store

**Decode Nodes**
* Memory bandwidth dense
* Low ITL target <=25ms
* Stream tokens autoregressively
* Read KV blocks from store

## 3. KV Transfer

* Physical KV blocks produced by Prefill are transferred via RDMA/InfiniBand RoCE
* Block Table metadata sent alongside
* Zero-copy reference where possible via shared NVMe pool

## 4. Request Lifecycle

1. Router detects large input > threshold
2. Route to Prefill Node
3. Prefill processes in 2048-token chunks, emits KV blocks
4. Handoff token includes block table + request ID
5. Decode Node resumes generation from last token
6. Client sees continuous SSE stream

## 5. Chunked Prefill Coordination

* `--max-num-batched-tokens 2048`
* Each iteration packs 1 prefill chunk + N decode tokens
* Guarantees streaming agents never stall

## 6. Failure Modes

* Prefill crash mid-job → retry prefill from last checkpointed chunk
* Decode lag → backpressure to router, shed low-priority requests
* KV transfer loss → idempotent replay via request ID

## 7. Configuration

Prefill Node:
```
--enable-chunked-prefill
--max-num-batched-tokens 4096
--gpu-memory-utilization 0.85
```

Decode Node:
```
--disable-log-requests
--gpu-memory-utilization 0.90
--max-num-seqs 128
```

## 8. Metrics

* prefill_tokens_per_sec
* decode_itl_seconds
* kv_transfer_bytes
* handoff_latency_seconds

## 9. Success Criteria

* ITL for streaming agents remains <=30ms during 15k token prefill
* Throughput increase >= 40% vs co-located
* No increase in TTFT for cached prefixes

## 10. Risks

* Network latency dominates if RDMA unavailable
* Complexity of state handoff
* Debugging split traces
