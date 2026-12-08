#!/usr/bin/env python3
"""
KV Transfer for Disaggregated Prefill/Decode.

Simulates RDMA transfer of KV blocks via shared file.
"""

import json
import os
from pathlib import Path
from typing import Dict


KV_STORE = Path("logs/kv_store")


def store_kv(request_id: str, blocks: Dict):
    KV_STORE.mkdir(parents=True, exist_ok=True)
    path = KV_STORE / f"{request_id}.json"
    with open(path, "w") as f:
        json.dump(blocks, f)
    return path


def load_kv(request_id: str) -> Dict:
    path = KV_STORE / f"{request_id}.json"
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def handoff(request_id: str, prefill_port: int, decode_port: int):
    kv = load_kv(request_id)
    # Simulate transfer
    log_path = Path("logs/handoff.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "request_id": request_id,
        "prefill_port": prefill_port,
        "decode_port": decode_port,
        "kv_blocks": len(kv),
    }
    with open(log_path, "a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry
