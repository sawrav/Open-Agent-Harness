#!/usr/bin/env python3
"""
RDMA KV Transfer simulation.

In production, replace with libibverbs / UCX.
"""

import json
from pathlib import Path


KV_STORE = Path("logs/kv_store")


def transfer(request_id: str, src_port: int, dst_port: int):
    src_path = KV_STORE / f"{request_id}.json"
    if not src_path.exists():
        return False
    # Simulate zero-copy via file move
    dst_path = KV_STORE / f"{request_id}_to_{dst_port}.json"
    dst_path.write_bytes(src_path.read_bytes())
    # Log transfer
    log = Path("logs/kv_transfer.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        f.write(json.dumps({"request_id": request_id, "src": src_port, "dst": dst_port}) + "\n")
    return True
