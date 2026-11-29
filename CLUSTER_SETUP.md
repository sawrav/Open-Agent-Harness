# Cluster Setup - Zero Configuration

## Quick Start (3 Commands)

```bash
# 1. One-time setup
python scripts/setup_cluster.py

# 2. Launch cluster
python scripts/launch_cluster.py --nodes 2

# 3. Check status
python scripts/cluster_manager.py status
```

## Setup Reduction Summary

### Before: 12+ steps
1. Create logs directory
2. chmod scripts
3. Edit config files
4. Start vLLM nodes manually
5. Register nodes with router
6. Start router
7. Start gateway
8. Monitor health
9. Manage scaling
10. Update configs
11. Handle failures
12. Cleanup on shutdown

### After: 3 steps
1. `python scripts/setup_cluster.py`
2. `python scripts/launch_cluster.py`
3. `python scripts/cluster_manager.py status`

## Architecture

```
┌─────────────────────────────────────┐
│         Launch Cluster              │
│  scripts/launch_cluster.py          │
└──────────────┬──────────────────────┘
               │
       ┌───────┴───────┐
       ▼               ▼
┌─────────────┐  ┌─────────────┐
│  Cluster    │  │  Cluster    │
│  Config     │  │  Manager    │
│  YAML       │  │  Python     │
└─────────────┘  └─────────────┘
       │               │
       ▼               ▼
┌─────────────────────────────────────┐
│      Multi-Node Orchestrator        │
│  Auto-discovery + Health checks     │
└──────────────┬──────────────────────┘
               │
       ┌───────┴───────┐
       ▼               ▼
┌─────────────┐  ┌─────────────┐
│   vLLM      │  │   vLLM      │
│   Node 0    │  │   Node 1    │
│   :8000     │  │   :8001     │
└─────────────┘  └─────────────┘
       │               │
       └───────┬───────┘
               ▼
        ┌─────────────┐
        │   Router    │
        │   v2        │
        │   :8004     │
        └─────────────┘
               │
               ▼
        ┌─────────────┐
        │  Gateway    │
        │   :8001     │
        └─────────────┘
```

## Commands

### Setup
```bash
python scripts/setup_cluster.py
```

### Launch
```bash
# Auto-detect environment
python scripts/launch_cluster.py

# Specific environment
python scripts/launch_cluster.py --env local
python scripts/launch_cluster.py --env docker
python scripts/launch_cluster.py --env k8s

# With options
python scripts/launch_cluster.py --nodes 4 --model Qwen/QwQ-32B
```

### Manage
```bash
# Apply configuration
python scripts/cluster_manager.py apply

# Check status
python scripts/cluster_manager.py status

# Scale cluster
python scripts/cluster_manager.py scale 4

# Destroy cluster
python scripts/cluster_manager.py destroy
```

### Legacy (still works)
```bash
./scripts/run_multi_node.sh 2 meta-models/Muse-Glimmer-30B
```

## Configuration

Edit `config/cluster.yaml` for declarative configuration:

```yaml
cluster:
  nodes:
    count: 2
    base_port: 8000
    model: meta-models/Muse-Glimmer-30B
  
  router:
    enabled: true
    port: 8004
    
  gateway:
    enabled: true
    port: 8001
```

## Files Created

- `config/cluster.yaml` - Declarative config
- `router/upstreams.json` - Auto-managed
- `logs/` - Node logs
- `scripts/setup_cluster.py` - One-time init
- `scripts/launch_cluster.py` - Zero-config launch
- `scripts/cluster_manager.py` - Lifecycle management

## Benefits

✅ Single command launch
✅ Declarative configuration
✅ Auto-discovery
✅ Health monitoring
✅ Graceful shutdown
✅ Environment detection
✅ Zero manual steps
✅ Idempotent operations
