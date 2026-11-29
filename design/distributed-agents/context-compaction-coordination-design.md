# Design Document: Context Compaction & Token Budget Coordination

**Document ID:** OAH-DESIGN-004
**Status:** DRAFT
**Owner:** Agent Platform
**Related:** RFC-2026-OAH-001 §10.2

## 1. Problem

Agentic conversations grow unbounded. Reasoning models emit chain-of-thought, tool outputs inject 10k+ tokens. Context overflow causes vLLM rejection and agent stall.

## 2. Goals

* Prevent context overflow before hitting engine limits
* Maintain KV cache efficiency after compaction
* Transparent to agent frameworks

## 3. Token Counting

Primary: vLLM `/v1/tokenize` exact count
Fallback: chars // 4 estimate

Count per message + 4 overhead tokens.

## 4. Triggers

* Threshold: >=80% of CTX_SIZE
* Interval: every 20k new tokens since last compact
* Overflow error from vLLM → immediate compact + retry

## 5. Compaction Strategy

1. Split history at last N user/assistant pairs [keep_recent=4]
2. Summarise old messages via isolated LLM call
3. Replace old block with summary message
4. Reset delta counters

Hard truncate fallback if summarisation fails or input too large.

## 6. KV Cache Reclamation

vLLM reclaims KV automatically on next prefill of shortened history. No manual API needed.

Gateway signals compaction via message:
```
[Summary of X earlier messages]
...
```

## 7. Coordination with Gateway

Gateway holds token budget manager:
* Pre-flight token probe
* If projected > 0.9 CTX_SIZE → pre-compact
* Post-turn auto-compact → inject silent continuation prompt

## 8. Isolation

Summarisation uses separate httpx client, not main LLMClient, to avoid overwriting last_result.

## 9. Metrics

* context_tokens_total
* compaction_events_total
* compaction_tokens_saved
* overflow_retries_total

## 10. Success Criteria

* Zero unhandled context overflow errors in production
* Average context after compaction < 10% of CTX_SIZE
* No loss of task-critical facts [validated via regression tests]

## 11. Risks

* Summarisation drift over many cycles
* Latency spike during compaction
* Tool results loss if summary too aggressive
