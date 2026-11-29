# Multi-Node Quick Start

## One-Command Launch

```bash
# Launch 2-node cluster with router + gateway
./scripts/run_multi_node.sh 2 meta-models/Muse-Glimmer-30B

# Or with Python orchestrator
python scripts/multi_node_orchestrator.py --all --nodes 2
```

## Docker Compose

```bash
# Launch full multi-node stack
docker compose -f docker-compose.multi.yml up --build
```

## What Changed

**Before:**
1. `chmod +x scripts/run_vllm_multi_node.sh`
2. `./scripts/run_vllm_multi_node.sh 2 ...`
3. `python scripts/scale_router.py http://localhost:8000`
4. `python scripts/scale_router.py http://localhost:8001`
5. `python -m router.prefix_router`
6. `python -m gateway.harness_gateway`

**After:**
1. `./scripts/run_multi_node.sh 2 meta-models/Muse-Glimmer-30B`

## Features

- Auto node discovery & health checks
- Automatic router registration
- Graceful shutdown
- Hot-reload configuration
- Prometheus metrics
- Docker & native support

## Environment Variables

- `VLLM_MODEL` - Model to serve
- `BASE_PORT` - Starting port for nodes
- `NUM_NODES` - Number of nodes
- `AUTO_DISCOVER_NODES` - Enable auto-discovery
