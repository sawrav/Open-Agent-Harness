"""
router/prefix_router.py
Prefix-aware routing with consistent hashing.
"""

from typing import List
import hashlib


class PrefixRouter:
    def __init__(self, nodes: List[str]):
        self.nodes = nodes

    def route(self, prefix_hash: int) -> str:
        if not self.nodes:
            raise ValueError("No nodes configured")
        idx = int(
            hashlib.sha256(str(prefix_hash).encode()).hexdigest(),
            16,
        ) % len(self.nodes)
        return self.nodes[idx]

    def add_node(self, node: str):
        if node not in self.nodes:
            self.nodes.append(node)

    def remove_node(self, node: str):
        if node in self.nodes:
            self.nodes.remove(node)
