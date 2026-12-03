"""
Prefill-aware router for disaggregated serving.

Routes large input requests to prefill nodes, then hands off to decode.
"""

import json
import hashlib
from typing import Dict, List


class PrefillAwareRouter:
    def __init__(self, prefill_nodes: List[Dict], decode_nodes: List[Dict], threshold: int = 2048):
        self.prefill_nodes = prefill_nodes
        self.decode_nodes = decode_nodes
        self.threshold = threshold

    def hash_prefix(self, prefix: str) -> int:
        return int(hashlib.murmurhash3_32(prefix.encode()).hex, 16) if hasattr(hashlib, 'murmurhash3_32') else hash(prefix)

    def route(self, request: Dict) -> Dict:
        input_tokens = request.get("input_tokens", 0)
        prefix = request.get("prefix", "")
        if input_tokens > self.threshold:
            # Route to prefill
            idx = self.hash_prefix(prefix) % len(self.prefill_nodes)
            prefill = self.prefill_nodes[idx]
            # Handoff to decode
            decode_idx = self.hash_prefix(prefix) % len(self.decode_nodes)
            decode = self.decode_nodes[decode_idx]
            return {
                "stage": "prefill",
                "node": prefill,
                "handoff": decode,
            }
        else:
            idx = self.hash_prefix(prefix) % len(self.decode_nodes)
            return {
                "stage": "decode",
                "node": self.decode_nodes[idx],
            }


def load_nodes(path):
    import os
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return []


if __name__ == "__main__":
    prefill = load_nodes("config/prefill_nodes.json")
    decode = load_nodes("config/decode_nodes.json")
    router = PrefillAwareRouter(prefill, decode)
    # Example
    req = {"input_tokens": 10000, "prefix": "system prompt"}
    print(router.route(req))
