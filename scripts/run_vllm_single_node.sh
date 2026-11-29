#!/usr/bin/env bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export CUDA_VISIBLE_DEVICES=0

vllm serve meta-models/Muse-Glimmer-30B \
  --host 0.0.0.0 \
  --port 8000 \
  --dtype bfloat16 \
  --quantization fp8 \
  --kv-cache-dtype fp8 \
  --max-model-len 65536 \
  --gpu-memory-utilization 0.90 \
  --block-size 16 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --max-num-batched-tokens 2048 \
  --max-num-seqs 64 \
  --enable-reasoning \
  --reasoning-parser muse_glimmer \
  --enable-auto-tool-choice \
  --tool-call-parser pythonic \
  --api-key "not-needed"
