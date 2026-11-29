#!/usr/bin/env bash
# Multi-node vLLM scaling script
# Usage: ./run_vllm_multi_node.sh <num_nodes> <model>

set -euo pipefail

NUM_NODES=${1:-2}
MODEL=${2:-meta-models/Muse-Glimmer-30B}
BASE_PORT=8000

echo "Launching vLLM on $NUM_NODES nodes for $MODEL"

for i in $(seq 0 $((NUM_NODES-1))); do
  PORT=$((BASE_PORT + i))
  HOSTNAME="node-$i"
  echo "Starting node $HOSTNAME on port $PORT"
  nohup bash -c "vllm serve $MODEL --host 0.0.0.0 --port $PORT --enable-prefix-caching --enable-chunked-prefill --tensor-parallel-size 1" > "logs/vllm-$i.log" 2>&1 &
done

wait
echo "All nodes started"
