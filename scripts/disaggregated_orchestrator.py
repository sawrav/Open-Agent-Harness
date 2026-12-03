#!/usr/bin/env python3
"""
Disaggregated Prefill/Decode Orchestrator

Manages separate prefill and decode node pools with KV handoff.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Dict


PREFILL_CONFIG = "config/prefill_nodes.json"
DECODE_CONFIG = "config/decode_nodes.json"
HANDOFF_LOG = "logs/handoff.jsonl"


def load_nodes(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return []


def save_nodes(path, nodes):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(nodes, f, indent=2)


def start_prefill_node(port: int, model: str):
    cmd = [
        "vllm", "serve", model,
        "--host", "0.0.0.0",
        "--port", str(port),
        "--enable-chunked-prefill",
        "--max-num-batched-tokens", "4096",
        "--gpu-memory-utilization", "0.85",
        "--enable-prefix-caching",
        "--max-model-len", "131072",
        "--kv-cache-dtype", "fp8",
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    print(f"Starting prefill node on port {port}")
    subprocess.Popen(cmd, env=env)


def start_decode_node(port: int, model: str):
    cmd = [
        "vllm", "serve", model,
        "--host", "0.0.0.0",
        "--port", str(port),
        "--gpu-memory-utilization", "0.90",
        "--max-num-seqs", "128",
        "--enable-prefix-caching",
        "--max-model-len", "131072",
        "--kv-cache-dtype", "fp8",
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    print(f"Starting decode node on port {port}")
    subprocess.Popen(cmd, env=env)


def log_handoff(request_id: str, prefill_port: int, decode_port: int):
    entry = {
        "request_id": request_id,
        "prefill_port": prefill_port,
        "decode_port": decode_port,
    }
    Path(HANDOFF_LOG).parent.mkdir(parents=True, exist_ok=True)
    with open(HANDOFF_LOG, "a") as f:
        f.write(json.dumps(entry) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Disaggregated Prefill/Decode Orchestrator")
    parser.add_argument("--prefill-nodes", type=int, default=1)
    parser.add_argument("--decode-nodes", type=int, default=2)
    parser.add_argument("--model", default="meta-models/Muse-Glimmer-30B")
    parser.add_argument("--base-port", type=int, default=9000)
    args = parser.parse_args()

    prefill_ports = list(range(args.base_port, args.base_port + args.prefill_nodes))
    decode_ports = list(range(args.base_port + 1000, args.base_port + 1000 + args.decode_nodes))

    for port in prefill_ports:
        start_prefill_node(port, args.model)
    for port in decode_ports:
        start_decode_node(port, args.model)

    prefill_nodes = [{"port": p, "model": args.model} for p in prefill_ports]
    decode_nodes = [{"port": p, "model": args.model} for p in decode_ports]

    save_nodes(PREFILL_CONFIG, prefill_nodes)
    save_nodes(DECODE_CONFIG, decode_nodes)

    print("Disaggregated cluster started")
    print(f"Prefill nodes: {prefill_ports}")
    print(f"Decode nodes: {decode_ports}")


if __name__ == "__main__":
    main()
