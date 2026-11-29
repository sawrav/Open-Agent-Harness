# Design Document: Multi-GPU Scale-Up via Tensor & Pipeline Parallelism

**Document ID:** OAH-DESIGN-005
**Status:** DRAFT
**Owner:** ML Infra
**Related:** RFC-2026-OAH-001 §9.1

## 1. Objective

Scale Muse-Glimmer-30B and larger variants beyond single GPU limits via intra-node parallelism.

## 2. Parallelism Modes

### Tensor Parallelism [TP]
* Split each transformer layer horizontally across GPUs
* All-reduce per layer via NVLink
* Best for reducing ITL and pooling VRAM
* Config: --tensor-parallel-size N

### Pipeline Parallelism [PP]
* Split layers vertically across GPUs
* Activation passing between stages
* Lower interconnect requirement
* Config: --pipeline-parallel-size M

## 3. Sizing

Example A100 80GB x4:
* Model weights FP8 ~32GB → 8GB per GPU
* KV cache 40GB → 10GB per GPU
* Overhead 4GB
* Total utilization ~90%

Supports 30 concurrent agents @ 20k ctx average.

## 4. Launch Configuration

```
vllm serve meta-models/Muse-Glimmer-30B \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 1 \
  --distributed-executor-backend ray \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --enable-chunked-prefill
```

## 5. Interconnect Requirements

* TP requires NVLink >= 600GB/s
* PP tolerates PCIe
* Ray handles process placement

## 6. Gateway Compatibility

No client changes. Gateway sees same OpenAI endpoint. vLLM handles sharding transparently.

## 7. Testing

* ITL measurement per TP size
* Throughput vs concurrency sweep
* Prefix cache hit rate stability

## 8. Risks

* All-reduce latency grows with TP size
* Pipeline bubbles reduce throughput for small batches
* Debugging distributed crashes

## 9. Metrics

* tp_allreduce_latency_seconds
* pp_stage_idle_ratio
* gpu_memory_per_device_bytes

## 10. Success Criteria

* ITL <=25ms with TP=4
* 2x concurrent agent density vs single GPU
* No regression in prefix cache hit rate
