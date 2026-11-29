#!/usr/bin/env bash
# One-command multi-node cluster launcher
# Reduces setup from 3 scripts to 1 command

set -euo pipefail

NUM_NODES=${1:-2}
MODEL=${2:-meta-models/Muse-Glimmer-30B}
BASE_PORT=${3:-8000}
START_ROUTER=${4:-true}
START_GATEWAY=${5:-false}

echo "🎯 OpenAgentHarness Multi-Node Cluster"
echo "======================================"
echo "Nodes: $NUM_NODES"
echo "Model: $MODEL"
echo "Base port: $BASE_PORT"
echo ""

# Create logs directory
mkdir -p logs

# Launch orchestrator
exec python scripts/multi_node_orchestrator.py \
    --nodes "$NUM_NODES" \
    --model "$MODEL" \
    --base-port "$BASE_PORT" \
    --router "$START_ROUTER" \
    --gateway "$START_GATEWAY"
