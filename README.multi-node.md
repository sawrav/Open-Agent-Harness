# Multi-Node Cluster — Simplified Setup

## Quick Start (One Command)

```bash
# Launch 2-node cluster with auto-discovery
./scripts/run_multi_node.sh 2 meta-models/Muse-Glimmer-30B

# With router + gateway
python scripts/multi_node_orchestrator.py --all --nodes 2
```

## Docker Compose

```bash
docker compose -f docker-compose.multi.yml up --build
```

## Setup Reduction Summary

**Before:** 6 manual steps across 3 scripts
**After:** 1 command with auto-discovery

### Old Workflow
```bash
chmod +x scripts/run_vllm_multi_node.sh
mkdir -p logs
./scripts/run_vllm_multi_node.sh 2 meta-models/Muse-Glimmer-30B
python scripts/scale_router.py http://localhost:8000
python scripts/scale_router.py http://localhost:8001
python -m router.prefix_router
python -m gateway.harness_gateway
```

### New Workflow
```bash
./scripts/run_multi_node.sh 2 meta-models/Muse-Glimmer-30B
```

## Features Added

- **Auto-discovery**: Nodes register automatically
- **Health monitoring**: Automatic removal of unhealthy nodes
- **Hot-reload**: Configuration updates without restart
- **Graceful shutdown**: Clean termination on Ctrl+C
- **Unified orchestration**: Single process manages cluster
- **Docker support**: `docker-compose.multi.yml` included
- **Metrics**: Prometheus metrics on `/stats`

## Files Added

- `scripts/multi_node_orchestrator.py` - Unified orchestrator
- `scripts/run_multi_node.sh` - One-command launcher
- `router/prefix_router_v2.py` - Enhanced router with health checks
- `router/upstreams.json` - Auto-managed configuration
- `docker-compose.multi.yml` - Docker multi-node stack
- `MULTI_NODE_QUICKSTART.md` - Quick reference

## Environment Variables

```bash
VLLM_MODEL=meta-models/Muse-Glimmer-30B
NUM_NODES=2
BASE_PORT=8000
AUTO_DISCOVER_NODES=true
```

## API Endpoints

- Router stats: `http://localhost:8004/stats`
- Router health: `http://localhost:8004/health`
- Add node: `POST /nodes?url=http://localhost:8001`
- Route: `POST /route?prefix_hash=123`

See `MULTI_NODE_QUICKSTART.md` for full details.
