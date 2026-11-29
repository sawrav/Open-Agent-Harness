# Multi-Node Scaling Design

## vLLM Multi-Node
* Each node runs vLLM with prefix caching
* Nodes registered with router
* Load balancing via consistent hashing

## Scaling Script
run_vllm_multi_node.sh launches N nodes with incremental ports
scale_router.py updates router upstream list

## Orchestration
Use docker-compose scale or Kubernetes HPA based on vllm_num_requests_waiting
