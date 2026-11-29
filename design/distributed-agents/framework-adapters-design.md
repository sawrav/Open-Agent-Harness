# Design Document: Framework Adapters for AWS Strands, LangGraph, CrewAI

**Document ID:** OAH-DESIGN-006
**Status:** DRAFT
**Owner:** Integration Engineering
**Related:** RFC-2026-OAH-001 §7

## 1. Goal

Zero-code-change integration of AWS Strands, LangGraph, CrewAI with the Open-Agent Harness Gateway. All frameworks point to the same OpenAI-compatible endpoint.

## 2. Adapter Pattern

Each adapter is a thin config wrapper that:
* Sets base_url to Gateway
* Normalizes model_id to meta-models/Muse-Glimmer-30B
* Propagates thinking/tool flags
* Preserves streaming and reasoning_content

## 3. AWS Strands Adapter

```python
from strands_agents.models import OpenAIModel
vllm_model = OpenAIModel(
    model_id="meta-models/Muse-Glimmer-30B",
    client_args={"base_url":"http://gateway:8000/v1","api_key":"not-needed"},
    params={"temperature":0.2,"max_tokens":4096,"extra_body":{"enable_thinking":True}}
)
```

Notes:
* Event-driven swarms, peer-to-peer A2A
* Gateway handles canonicalization

## 4. LangGraph Adapter

```python
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(
    model="meta-models/Muse-Glimmer-30B",
    base_url="http://gateway:8000/v1",
    api_key="not-needed",
    streaming=True,
    model_kwargs={"extra_body":{"enable_thinking":True}}
).bind_tools([...])
```

Notes:
* StateGraph checkpoints preserved
* ToolNode executes locally

## 5. CrewAI Adapter

```python
from crewai import LLM
harness_llm = LLM(
    model="openai/meta-models/Muse-Glimmer-30B",
    base_url="http://gateway:8000/v1",
    api_key="not-needed",
    temperature=0.3
)
```

Notes:
* Hierarchical manager agents
* Same LLM instance reused across crew

## 6. Common Requirements

* All adapters must send tools in canonical order
* Gateway strips framework-specific metadata
* Streaming SSE must forward reasoning_content

## 7. Testing Matrix

* 4-agent CrewAI workflow → cache hit >=85%
* LangGraph cyclic loop 20 steps → no overflow
* Strands parallel swarm 8 agents → ITL <=25ms

## 8. Metrics

* adapter_requests_total per framework
* adapter_error_rate
* adapter_token_usage

## 9. Success Criteria

* No modifications to framework core code
* Interchangeable LLM backend
* Identical SLOs across frameworks
