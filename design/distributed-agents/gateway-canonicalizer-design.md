# Design Document: Open-Agent Harness Gateway & Prompt Canonicalizer

**Document ID:** OAH-DESIGN-001
**Status:** DRAFT
**Owner:** Platform Engineering
**Related:** RFC-2026-OAH-001

## 1. Purpose

The Gateway is the mediation and optimization plane between distributed agent orchestrators [AWS Strands, LangGraph, CrewAI] and the vLLM inference plane. Its primary non-trivial responsibility is **deterministic prompt canonicalization** to maximize Automatic Prefix Caching hit rate in vLLM's Radix Tree.

Without canonicalization, identical system/tool prefixes are serialized differently per framework, causing cache misses, KV recomputation, and TTFT spikes.

## 2. Scope

In scope:
* Canonical Prompt & Tool Normalizer
* Request ingress, auth, concurrency semaphore, token budgeting
* SSE bridge for reasoning_content demux
* Metrics emission

Out of scope:
* Agent orchestration logic itself
* vLLM kernel modifications

## 3. Canonical Structure

Canonical Request = [Header] ∥ [T_sorted] ∥ [S_global] ∥ [P_agent] ∥ [C_task] ∥ [H_history]

Where:
* Header: immutable system prologue
* T_sorted: JSON schemas of active tools, sorted alphabetically by `function.name`, whitespace stripped, keys canonicalized
* S_global: shared workspace policies
* P_agent: framework-specific persona
* C_task: root user prompt
* H_history: evolving conversation + tool results

## 4. Tool Canonicalization Algorithm

```
def canonicalize_tools(tools):
    sorted_tools = sorted(tools, key=lambda t: t.get("function",{}).get("name",""))
    for tool in sorted_tools:
        fn = tool.get("function",{})
        cleaned = {
          "type":"function",
          "function":{
            "name": fn.get("name"),
            "description": fn.get("description","").strip(),
            "parameters": fn.get("parameters",{})
          }
        }
    return cleaned
```

Guarantees identical JSON serialization regardless of framework presentation.

## 5. Gateway Pipeline

1. Request Ingress & Auth Handler
2. Canonical Prompt & Tool Normalizer
3. Dynamic Concurrency Semaphore [max_num_seqs]
4. Context & Token Budget Manager [v1/tokenize probe]
5. SSE Bridge [thinking / content / tool call demux]

## 6. Concurrency Control

* Semaphore size = vLLM `--max-num-seqs` - headroom
* Priority queue: Strands swarm > LangGraph critical path > CrewAI background
* Backpressure via HTTP 429 with Retry-After

## 7. Token Budgeting

* Probe vLLM `/v1/tokenize` before forwarding
* Reject if projected tokens > 0.9 * CTX_SIZE
* Auto-trigger compaction at 0.8 threshold

## 8. Interfaces

**Input:** OpenAI Chat Completions streaming request
**Output:** Identical OpenAI streaming response, with canonicalized prompt internally

## 9. Success Criteria

* Prefix cache hit rate >= 85% across frameworks
* TTFT for cached prefix <= 250ms
* Zero changes required in Strands/LangGraph/CrewAI client code

## 10. Risks

* Frameworks injecting non-deterministic fields → mitigate via whitelist stripping
* Large tool schemas → pre-compute canonical hash at startup

## 11. Implementation Notes

FastAPI + asyncio, shared in-memory Radix hint cache, Prometheus metrics:
* gateway_requests_total
* gateway_cache_hit_rate
* gateway_ttft_seconds
