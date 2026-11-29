"""
scripts/scale_router.py
Dynamically update router upstream list.
"""

import json
import os
import sys


ROUTER_CONFIG = "router/upstreams.json"


def add_node(url):
    data = {}
    if os.path.exists(ROUTER_CONFIG):
        with open(ROUTER_CONFIG) as f:
            data = json.load(f)
    nodes = data.get("upstreams", [])
    if url not in nodes:
        nodes.append(url)
    data["upstreams"] = nodes
    with open(ROUTER_CONFIG, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Added {url}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: scale_router.py <node_url>")
        sys.exit(1)
    add_node(sys.argv[1])
