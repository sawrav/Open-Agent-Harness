# Open-Agent-Harness

> **Inculcating the efficiencies of LLM serving architecture directly into the agent harness for multi-agent coordination and scaling—across AWS Strands, LangGraph, and CrewAI.**

A lightweight, extensible agentic harness for running open-weight reasoning models locally or across distributed clusters. Fully async, token-streaming, with tool-calling, live reasoning output, and automatic memory compaction.

Supports **single-node local operation on macOS** and **distributed multi-node / Kubernetes** deployments with an OpenAI-compatible gateway, prefix-aware router, token budgeting, tracing, and compaction hooks.

Default model: **[Muse Glimmer 30B](https://huggingface.co/meta-models/Muse-Glimmer-30B)** — Meta's on-device agentic reasoning model (131k context window). Any OpenAI-compatible open-weight serving engine (such as [vLLM](https://github.com/vllm-project/vllm)) and model works by setting a single environment variable.

**Live site:** `https://github.com/sawrav/Open-Agent-Harness`

---

## Table of Contents

- [Why Open-Agent-Harness?](#why-open-agent-harness)
- [Features](#features)
- [Quick Start - Multi-Node](#quick-start---multi-node)
- [Requirements](#requirements)
- [Local macOS Setup](#local-macos-setup)
- [Distributed Multi-Node Setup](#distributed-multi-node-setup)
- [Kubernetes Deployment](#kubernetes-deployment)
- [Gateway & Router Operation](#gateway--router-operation)
- [Integrations](#integrations)
- [Usage](#usage)
- [Switching models](#switching-models)
- [REPL commands](#repl-commands)
- [Thinking modes](#thinking-modes)
- [Built-in tools](#built-in-tools)
- [Built-in skills](#built-in-skills)
- [Memory compaction](#memory-compaction)
- [Multi-node benchmarking](#multi-node-benchmarking)
- [Adding a new tool](#adding-a-new-tool)
- [Adding a new skill](#adding-a-new-skill)
- [Configuration reference](#configuration-reference)
- [Project structure](#project-structure)
- [License](#license)

---

## Why Open-Agent-Harness?

### The Problem: Standard LLM Serving Breaks on Multi-Agent Loops
Traditional inference stacks are built for linear, single-turn chat—not autonomous multi-agent workflows. Running **AWS Strands**, **LangGraph**, or **CrewAI** against unoptimized serving engines quickly hits four bottlenecks:

1. **Redundant Compute & KV Cache Thrashing:** Multi-agent teams (Planner, Researcher, Coder, Critic) repeat 2,000–10,000+ tokens of shared system prompts and tool JSON schemas on every turn. Without prompt canonicalization and prefix-aware routing, every hop recomputes identical prefixes or evicts active states from VRAM.
2. **Prefill Latency Spikes:** When an agent ingests a 15,000-token file read or search output, unchunked prefills lock the GPU and stall token streaming for other concurrent agents.
3. **VRAM Fragmentation:** Pre-allocating contiguous memory for 131k-token context windows wastes 70–85% of GPU memory, limiting concurrency to 1–2 agents per GPU.
4. **Cloud Lock-In & Runaway Token Spend:** Recursive tool-calling loops multiply proprietary API bills while forcing teams to re-implement observability, compaction, and model adapters per framework.

### What We're Trying to Achieve
We are attempting to **inculcate the efficiencies of LLM serving architecture directly into the agent harness for multi-agent coordination and scaling**:

* **Serving-Aware Multi-Agent Coordination:** Bring **PagedAttention-style virtualized KV memory**, **Radix-tree prefix caching**, **chunked prefill**, and **continuous batching** together with Gateway-level prompt/tool canonicalization and prefix-affinity routing—targeting **≥ 85% single-node (≥ 80% distributed) prefix cache hit rates**, **≤ 300 ms cached TTFT**, and **≤ 25 ms p95 Inter-Token Latency** (see [`design/distributed-agents/`](design/distributed-agents/vllm-harness-design-doc.md)).
* **Zero-Rewrite Multi-Framework Portability:** Point **AWS Strands**, **LangGraph**, or **CrewAI** at a single OpenAI-compatible Gateway (`http://localhost:8001/v1`) and get shared KV cache reuse, `/v1/tokenize` budget guards, compaction, tracing, and Prometheus metrics out of the box.
* **Sovereign Scale from 1 GPU to Multi-Node Clusters:** Start locally on a single machine with `Muse-Glimmer-30B` and scale out with one-command multi-node orchestration, health-scored prefix routing, Docker Compose, and Kubernetes manifests.

---

## Features

- **Async streaming** — tokens written instantly via raw httpx SSE
- **`<thinking>` block rendering** — live reasoning streaming
- **Tool calling** — concurrent multi-tool execution
- **Autodiscovery** — drop `.py` under `tools/` or `SKILL.md` to extend
- **Thinking modes** — `fast` / `medium` / `slow` live switchable
- **Memory compaction** — auto token budgeting + LLM summarisation
- **Gateway layer** — FastAPI mediation with metrics, token budget, tracing, compaction hook
- **Prefix router** — consistent-hash routing for vLLM prefix cache maximization
- **Multi-node scaling** — one-command launch with auto-discovery, health checks, and dynamic scaling
- **Framework integrations** — LangGraph, CrewAI, Strands adapters
- **Zero-edit model switching** — env vars only

---

## Quick Start - Multi-Node

### One-Command Launch

```bash
# One-time setup
python scripts/setup_cluster.py

# Launch 2-node cluster with auto-discovery
python scripts/launch_cluster.py --nodes 2

# Or use the shell wrapper
./scripts/run_multi_node.sh 2 meta-models/Muse-Glimmer-30B
```

### Docker Compose

```bash
docker compose -f docker-compose.multi.yml up --build
```

### What Changed

**Before:** 6 manual steps across 3 scripts + manual router registration
**After:** 1 command with auto-discovery, health monitoring, and graceful shutdown

See [CLUSTER_SETUP.md](CLUSTER_SETUP.md) for detailed setup instructions and [MULTI_NODE_QUICKSTART.md](MULTI_NODE_QUICKSTART.md) for quick reference.

---

## Requirements

- Python 3.11+
- vLLM installed and accessible
- Hugging Face model access
- For distributed/K8s: kubectl, Docker, nvidia GPU nodes

---

## Local macOS Setup

```bash
git clone https://github.com/sawrav/Open-Agent-Harness.git
cd Open-Agent-Harness

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
pip install pytest flake8
```

### Start vLLM locally

```bash
vllm serve meta-models/Muse-Glimmer-30B \
  --max-model-len 131072 \
  --tensor-parallel-size 1 \
  --enable-reasoning \
  --reasoning-parser muse_glimmer
```

### Run the agent

```bash
python main.py
```

### Run tests

```bash
.venv/bin/python -m pytest tests/test_sandbox_integration.py -vv
flake8 gateway router scripts
```

Sandbox note: `tools/sandbox.py` falls back to `cwd` if `/workspace` does not exist on macOS.

---

## Distributed Multi-Node Setup

### Zero-Config Launch (New)

```bash
# Setup once
python scripts/setup_cluster.py

# Launch with auto-discovery
python scripts/launch_cluster.py --nodes 2 --model meta-models/Muse-Glimmer-30B

# Check status
python scripts/cluster_manager.py status
```

### Legacy Manual Setup

```bash
chmod +x scripts/run_vllm_multi_node.sh
mkdir -p logs
./scripts/run_vllm_multi_node.sh 2 meta-models/Muse-Glimmer-30B
```

This starts vLLM on ports 8000, 8001 with prefix caching.

### Update router upstreams (Legacy)

```bash
python scripts/scale_router.py http://localhost:8000
python scripts/scale_router.py http://localhost:8001
```

`router/upstreams.json` is updated dynamically.

### Health check

```bash
python scripts/node_health_check.py
```

### Benchmark multi-node

```bash
pip install requests
python benchmarks/benchmark_multi_node.py
```

---

## Kubernetes Deployment

### Apply manifests

```bash
kubectl apply -f k8s/vllm-node-deployment.yaml
kubectl apply -f k8s/gateway-deployment.yaml
kubectl apply -f k8s/hpa.yaml
```

Manifests:
- `k8s/vllm-node-deployment.yaml` — vLLM Deployment with 2 replicas, Service `vllm-service`, GPU requests
- `k8s/gateway-deployment.yaml` — Open-Agent Gateway Deployment, env `VLLM_ENDPOINTS`
- `k8s/hpa.yaml` — HPA on `vllm_num_requests_waiting`, min 2 max 8 replicas

### Port-forward for local testing

```bash
kubectl port-forward svc/vllm-service 8000:8000
kubectl port-forward svc/open-agent-gateway 8001:8001
```

---

## Gateway & Router Operation

### Gateway

```bash
python -m gateway.harness_gateway
```

Runs FastAPI on `0.0.0.0:8001`. Endpoints:
- `POST /v1/chat/completions` — mediated completions with token budget, compaction hook, tracing
- `GET /health`
- Metrics on `8002`

Environment:
- `VLLM_BASE` default `http://localhost:8000/v1`
- `VLLM_ENDPOINTS` for K8s

### Router

Enhanced prefix router with auto-discovery:

```bash
python -m router.prefix_router_v2
```

Metrics on `8004`. Features:
- Consistent hashing by canonical prefix
- Auto-discovery from `router/upstreams.json`
- Health checks every 10s
- Hot-reload configuration
- Health-score based routing

Legacy router:
```bash
python -m router.prefix_router
```

Metrics on `8003`.

### Compaction Service

```bash
python -m gateway.compaction_service
```

Exposes `POST /compact` and `GET /health`.

---

## Integrations

The harness exposes an OpenAI-compatible endpoint via the Gateway. Third-party agent frameworks can connect directly.

### Prerequisites

Start Gateway pointing at vLLM:

```bash
# Local
VLLM_BASE=http://localhost:8000/v1 python -m gateway.harness_gateway

# Kubernetes
kubectl port-forward svc/open-agent-gateway 8001:8001
```

Gateway URL: `http://localhost:8001/v1`

### LangGraph

Install deps:

```bash
pip install langgraph langchain-openai
```

Adapter example — `adapters/langgraph_adapter.py`:

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="meta-models/Muse-Glimmer-30B",
    base_url="http://localhost:8001/v1",
    api_key="not-needed",
    streaming=True,
    model_kwargs={"extra_body": {"enable_thinking": True}}
)
```

Use `llm` in your LangGraph StateGraph. Set `base_url` to the Gateway, not directly to vLLM, to get token budgeting, tracing, and compaction.

### CrewAI

Install deps:

```bash
pip install crewai
```

Adapter example — `adapters/crewai_adapter.py`:

```python
from crewai import LLM

harness_llm = LLM(
    model="openai/meta-models/Muse-Glimmer-30B",
    base_url="http://localhost:8001/v1",
    api_key="not-needed",
    temperature=0.3
)
```

Pass `harness_llm` to CrewAI Agents. The model name is prefixed with `openai/` for CrewAI compatibility.

### AWS Strands

Adapter example — `adapters/strands_adapter.py`:

```python
from strands_agents.models import OpenAIModel

vllm_model = OpenAIModel(
    model_id="meta-models/Muse-Glimmer-30B",
    client_args={
        "base_url": "http://localhost:8001/v1",
        "api_key": "not-needed"
    },
    params={
        "temperature": 0.2,
        "max_tokens": 4096,
        "extra_body": {"enable_thinking": True}
    }
)
```

### Kubernetes / Distributed

Point adapters to the Gateway service:

```bash
# Service DNS
base_url="http://open-agent-gateway:8001/v1"

# Or via port-forward
base_url="http://localhost:8001/v1"
```

All frameworks benefit from Gateway features: token budgeting, automatic compaction, metrics, and tracing.

---

## Usage

**Step 1 — Start vLLM** (see Local setup)

**Step 2 — Run agent**

```bash
python main.py
```

Startup banner shows model, tools, skills, mode.

---

## Switching models

```bash
VLLM_MODEL=meta-llama/Llama-3.1-8B-Instruct ENABLE_THINKING=false python main.py
VLLM_BASE_URL=http://10.0.0.5:8000/v1 VLLM_MODEL=meta-models/Muse-Glimmer-30B python main.py
```

---

## REPL commands

| Command | Description |
|---|---|
| `/mode <name>` | Switch thinking mode |
| `/compact` | Manual compaction |
| `/tools` | List tools |
| `/skills` | List skills |
| `/clear` | Clear history |
| `/help` | Help |
| `/exit` | Quit |

---

## Thinking modes

`fast` 512 tokens, `medium` 2048 default, `slow` 4096.

---

## Built-in tools

`read_file`, `write_file`, `list_directory`, `run_shell`, `fetch_url`

---

## Built-in skills

`git_operations`, `summarize`

---

## Memory compaction

Auto triggers at 80% context or every 20k tokens. Manual via `/compact`.

---

## Multi-node benchmarking

`benchmarks/benchmark_multi_node.py` posts to configured nodes and prints elapsed + status.

Update `NODES` list or point to K8s service.

---

## Adding a new tool

Create `tools/<name>.py` extending `BaseTool` with `async run()`.

## Adding a new skill

Create `tools/<folder>/SKILL.md` with frontmatter.

---

## Configuration reference

Key env vars:
- `VLLM_BASE_URL`
- `VLLM_MODEL`
- `CTX_SIZE`
- `ENABLE_THINKING`
- `TOOL_CALL_SUPPORTED`

See `config.py`.

---

## Project structure

```
Open-Agent-Harness/
├── main.py
├── agent.py
├── llm.py
├── registry.py
├── context_manager.py
├── config.py
├── requirements.txt
├── adapters/
│   ├── langgraph_adapter.py
│   ├── crewai_adapter.py
│   └── strands_adapter.py
├── gateway/
│   ├── harness_gateway.py
│   ├── compaction_service.py
│   ├── canonicalizer.py
│   ├── metrics.py
│   ├── token_budget.py
│   ├── trace.py
│   └── compaction_hook.py
├── router/
│   ├── prefix_router.py
│   ├── prefix_router_v2.py
│   ├── metrics.py
│   └── upstreams.json
├── k8s/
│   ├── vllm-node-deployment.yaml
│   ├── gateway-deployment.yaml
│   └── hpa.yaml
├── scripts/
│   ├── run_vllm_multi_node.sh
│   ├── run_multi_node.sh
│   ├── multi_node_orchestrator.py
│   ├── launch_cluster.py
│   ├── cluster_manager.py
│   ├── setup_cluster.py
│   ├── scale_router.py
│   └── node_health_check.py
├── config/
│   └── cluster.yaml
├── benchmarks/
│   └── benchmark_multi_node.py
└── tools/
```

---

## License

MIT
