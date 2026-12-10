# Open-Agent-Harness

> **Leveraging the efficiencies of a canonical LLM serving architecture directly into the agent harness for multi-agent coordination and scaling—across AWS Strands, LangGraph, and CrewAI.**

Most multi-agent deployments leave **70–85% of GPU capacity on the table** recomputing shared system prompts and tool schemas on every turn, stalling interactive agents behind massive tool outputs, and burning runaway API spend across disconnected frameworks. **Open-Agent-Harness** turns your local or VPC GPUs into a unified, high-density agent execution plane built around four core values:

* **Efficiency:** Eliminates redundant multi-agent prefill work and VRAM fragmentation through Gateway prompt/tool canonicalization, prefix-aware routing, and virtualized KV memory—targeting **≥ 85% single-node (≥ 80% distributed) prefix cache hit rates** so agents share state instead of thrashing GPU memory.
* **Performance:** Protects real-time streaming responsiveness during heavy 10k–15k+ token tool calls using chunked prefill, continuous batching, and **disaggregated Prefill/Decode orchestration**—targeting **≤ 300 ms cached TTFT** and **≤ 25 ms p95 Inter-Token Latency** with zero head-of-line stalls.
* **Cost:** Replaces compounding per-token cloud API bills on recursive agent loops with predictable, sovereign GPU economics—doubling concurrent agent density with FP8 KV caching, `/v1/tokenize` context compaction, and elastic Kubernetes/Helm scaling.
* **Multi-Framework Portability:** Connect **AWS Strands**, **LangGraph**, and **CrewAI** to a single OpenAI-compatible Gateway with zero rewrites—unlocking cross-framework cache sharing, unified Prometheus/Grafana observability, tracing, and sandboxed tool execution out of the box.

Default model: **[Muse Glimmer 30B](https://huggingface.co/meta-models/Muse-Glimmer-30B)** (131k context window). Runs natively from a **single macOS workstation** up to **distributed multi-node GPU and Kubernetes clusters**, with single-variable switching to any OpenAI-compatible open-weight model or serving engine (such as [vLLM](https://github.com/vllm-project/vllm)).

**Live site:** `https://github.com/sawrav/Open-Agent-Harness`

---

## Beyond vLLM

vLLM is a serving engine — it handles a request, returns tokens, and stops. Open-Agent-Harness is the agent execution plane built on top of it. Here is what that adds:

| Capability | vLLM alone | Open-Agent-Harness |
|---|---|---|
| **Multi-turn context** | Each request is independent | Tracks token delta across turns, summarises history before the window fills, resumes mid-task without user re-prompting |
| **KV cache efficiency at scale** | Radix-tree caching — only hits if prefixes are byte-identical | Gateway canonicalizer normalises tool schemas (`blake2b` hash) so every agent sharing a toolset reuses the same prefix, targeting ≥ 85% hit rates |
| **Heavy tool output handling** | Prefill and decode compete on the same GPU — large prompts stall decode | Routes >2048-token requests to dedicated prefill nodes; decode runs unblocked, targeting ≤ 300 ms cached TTFT |
| **Multi-framework concurrency** | No opinion on LangGraph, CrewAI, or Strands | Single OpenAI-compatible Gateway endpoint — all frameworks share the same KV state, token budget, and compaction logic |
| **Compaction on overflow** | Returns HTTP 400 on context exceeded | Intercepts the error, compacts history via LLM summarisation, retries transparently — no client error, no user intervention |
| **Agent-semantic observability** | Generic inference metrics | Per-framework TTFT, compaction event counts, budget-exceeded counters, and Grafana alert rules tuned to multi-agent SLOs |
| **Elastic scaling signal** | GPU utilisation | HPA on `vllm_num_requests_waiting` — scales to agent queue depth, the right signal for fan-out workloads |
| **Deployment range** | GPU server | Same agent code runs on a macOS workstation (llama-server) or an 8-GPU K8s cluster (vLLM + Helm) without code changes |

---

## Table of Contents

- [Beyond vLLM](#beyond-vllm)
- [How It Works](#how-it-works)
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

## How It Works

Traditional inference stacks optimize for linear, single-turn chat. Multi-agent workflows break those assumptions—repeating 2,000–10,000+ tokens of shared system prompts and tool schemas per turn, injecting 15k-token tool outputs mid-stream, and fragmenting VRAM across long-horizon reasoning loops.

Open-Agent-Harness embeds LLM serving architecture directly into the agent control plane to eliminate those bottlenecks end-to-end:

| Bottleneck | Serving Efficiency in the Harness | Implementation |
|---|---|---|
| **KV cache thrashing & redundant prefill** | Deterministic tool/prompt canonicalization + consistent prefix-affinity routing across nodes | [`gateway/canonicalizer.py`](gateway/canonicalizer.py), [`router/prefix_router_v2.py`](router/prefix_router_v2.py) |
| **Prefill latency spikes (TTFT starvation)** | Chunked prefill + disaggregated Prefill/Decode pool routing for large prompts (`>2048` tokens) | [`router/prefill_aware_router.py`](router/prefill_aware_router.py), [`scripts/disaggregated_orchestrator.py`](scripts/disaggregated_orchestrator.py) |
| **VRAM fragmentation & context overflow** | `/v1/tokenize` budget probes + automatic out-of-band compaction and KV reclaim | [`context_manager.py`](context_manager.py), [`gateway/token_budget.py`](gateway/token_budget.py), [`gateway/compaction_coordinator.py`](gateway/compaction_coordinator.py) |
| **Framework lock-in & fragmented ops** | Single OpenAI-compatible Gateway (`:8001/v1`) with tracing, Prometheus/Grafana SLOs, and sandboxed execution | [`gateway/harness_gateway.py`](gateway/harness_gateway.py), [`adapters/`](adapters/), [`tools/sandbox_executor.py`](tools/sandbox_executor.py) |

For the full architectural specification—including PagedAttention, Radix-tree caching, and target SLOs (**≥ 85% single-node / ≥ 80% distributed prefix cache hit rate**, **≤ 300 ms cached TTFT**, **≤ 25 ms p95 ITL**)—see [`design/distributed-agents/vllm-harness-design-doc.md`](design/distributed-agents/vllm-harness-design-doc.md).

---

## Features

### Serving-Grade Efficiency & Scaling
- **Prompt & tool canonicalization** — deterministically sorts tool declarations and hashes prefixes (`blake2b`) to maximize Radix-tree KV cache hits across agents
- **Health-aware prefix routing** — consistent hashing, hot-reloaded upstream discovery, and node health scoring ([`router/prefix_router_v2.py`](router/prefix_router_v2.py))
- **Disaggregated Prefill / Decode** — isolates compute-dense prefill pools from latency-sensitive decode pools with KV transfer orchestration and Helm templates
- **Automatic memory compaction** — `/v1/tokenize` budget enforcement and context compaction before hitting `CTX_SIZE` limits
- **One-command cluster orchestration** — zero-config multi-node launch with auto-discovery, health checks, Docker Compose, and Kubernetes/HPA manifests

### Multi-Framework & Developer Experience
- **Drop-in framework adapters** — zero-rewrite integration for **LangGraph**, **CrewAI**, and **AWS Strands** through a single Gateway endpoint
- **Async SSE streaming & live `<thinking>` blocks** — zero-buffer token streaming with separated reasoning (`delta.reasoning_content`) and concurrent tool calls
- **Autodiscovered tools & skills** — drop `.py` tools or `SKILL.md` playbooks under `tools/`, backed by path-restricted and Dockerized sandboxes
- **Observability & zero-edit model switching** — Prometheus metrics, Grafana dashboards/alerts, trace propagation, live thinking modes (`fast` / `medium` / `slow`), and env-var model selection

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
.venv/bin/python -m pytest tests/ -vv
flake8 gateway router scripts
```

Sandbox note: `tools/sandbox.py` falls back to `cwd` if `/workspace` does not exist on macOS, and `tools/sandbox_executor.py` isolates commands in Docker when available.

---

## Distributed Multi-Node Setup

### Cluster Launch & Lifecycle

```bash
# Setup once
python scripts/setup_cluster.py

# Launch with auto-discovery (updates router/upstreams.json automatically)
python scripts/launch_cluster.py --nodes 2 --model meta-models/Muse-Glimmer-30B

# Check status
python scripts/cluster_manager.py status
```

### Disaggregated Prefill / Decode (Split P/D)

Isolate compute-heavy prefill bursts from latency-sensitive token decoding across dedicated node pools:

```bash
# Launch 1 prefill pool (port 9000+) and 2 decode pools (port 10000+)
python scripts/disaggregated_orchestrator.py --prefill-nodes 1 --decode-nodes 2

# Test prefill-aware routing decision (> 2048 tokens -> prefill + decode handoff)
python -m router.prefill_aware_router
```

### Health Check & Benchmarking

```bash
python scripts/node_health_check.py
pip install requests httpx
python benchmarks/benchmark_multi_node.py
python benchmarks/benchmark_disaggregated.py
```

---

## Kubernetes Deployment

### Apply raw manifests

```bash
kubectl apply -f k8s/vllm-node-deployment.yaml
kubectl apply -f k8s/gateway-deployment.yaml
kubectl apply -f k8s/hpa.yaml
# Optional: disaggregated prefill/decode pools
kubectl apply -f k8s/prefill-decode.yaml
```

Manifests:
- `k8s/vllm-node-deployment.yaml` — vLLM Deployment with 2 replicas, Service `vllm-service`, GPU requests
- `k8s/gateway-deployment.yaml` — Open-Agent Gateway Deployment, env `VLLM_ENDPOINTS`
- `k8s/hpa.yaml` — HPA on `vllm_num_requests_waiting`, min 2 max 8 replicas
- `k8s/prefill-decode.yaml` — Dedicated `vllm-prefill` and `vllm-decode` GPU deployments

### Helm Chart & Observability

```bash
helm install open-agent-harness k8s/helm-chart/
```

Grafana dashboards and Prometheus alert rules (`HighDecodeITL`, `LowPrefixCacheHit`, `HighGPUCacheUsage`) live under `grafana/` and `monitoring/`.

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

Prefix-aware router with auto-discovery and health-score routing:

```bash
python -m router.prefix_router_v2
```

Metrics on `8004`. Features:
- Consistent hashing by canonical prefix
- Auto-discovery from `router/upstreams.json`
- Health checks every 10s
- Hot-reload configuration
- Health-score based routing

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

All three frameworks inherit the Gateway's shared efficiency plane—prefix caching via tool/prompt canonicalization, token budgeting, automatic compaction, Prometheus metrics, and distributed trace propagation.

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

Control the model's `<thinking>` token budget per turn (`fast`: `512` tokens, `medium`: `2048` default, `slow`: `4096` tokens) and switch live with `/mode`.

---

## Built-in tools

`read_file`, `write_file`, `list_directory`, `run_shell`, `fetch_url`

---

## Built-in skills

`git_operations`, `summarize`

---

## Memory compaction

Context compaction triggers automatically at 80% context utilization or every 20k new tokens (with `/v1/tokenize` probes and automatic KV cache reclaim on the next prefill), or manually via `/compact`.

---

## Multi-node benchmarking

- `benchmarks/benchmark_multi_node.py` — measures end-to-end latency and status across configured cluster nodes.
- `benchmarks/benchmark_disaggregated.py` — streams large prompts (`15k+` chars) to measure Inter-Token Latency (ITL) under heavy prefill load.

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
│   ├── compaction_coordinator.py
│   ├── canonicalizer.py
│   ├── metrics.py
│   ├── metrics_disagg.py
│   ├── token_budget.py
│   ├── trace.py
│   └── compaction_hook.py
├── router/
│   ├── prefix_router.py
│   ├── prefix_router_v2.py
│   ├── prefill_aware_router.py
│   ├── metrics.py
│   └── upstreams.json
├── k8s/
│   ├── vllm-node-deployment.yaml
│   ├── gateway-deployment.yaml
│   ├── prefill-decode.yaml
│   ├── hpa.yaml
│   └── helm-chart/
├── grafana/
│   ├── alerts/
│   └── dashboards/
├── monitoring/
│   ├── grafana_dashboard.json
│   └── prometheus_alerts.yml
├── scripts/
│   ├── run_vllm_single_node.sh
│   ├── run_vllm_multi_node.sh
│   ├── run_multi_node.sh
│   ├── multi_node_orchestrator.py
│   ├── disaggregated_orchestrator.py
│   ├── kv_transfer.py
│   ├── rdma_kv_transfer.py
│   ├── launch_cluster.py
│   ├── cluster_manager.py
│   ├── setup_cluster.py
│   ├── scale_router.py
│   └── node_health_check.py
├── config/
│   └── cluster.yaml
├── benchmarks/
│   ├── benchmark_multi_node.py
│   ├── benchmark_prefix_cache.py
│   └── benchmark_disaggregated.py
├── tests/
│   ├── test_prefix_cache.py
│   ├── test_disaggregated.py
│   └── test_sandbox_integration.py
├── design/distributed-agents/
└── tools/
```

---

## License

MIT
