# Deployment Manifest Design

## Services
- vllm: GPU inference
- gateway: FastAPI mediation with canonicalization, metrics, token budgeting
- router: Prefix-aware consistent hashing
- compaction-service: HTTP compaction endpoint

## Scaling
- Gateway horizontally scalable behind LB
- Router stateless
- vLLM scaled via multi-node

## Config
Environment variables for VLLM_BASE_URL, CTX_SIZE, etc.
