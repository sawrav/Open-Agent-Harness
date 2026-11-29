"""
benchmarks/benchmark_multi_node.py
Run benchmark across multiple nodes.
"""
import time
import requests

NODES = ["http://localhost:8000", "http://localhost:8001"]

def benchmark(node):
    start = time.time()
    r = requests.post(f"{node}/v1/chat/completions", json={
        "model": "meta-models/Muse-Glimmer-30B",
        "messages": [{"role":"user","content":"Hello"}],
        "stream": False
    })
    elapsed = time.time() - start
    print(node, elapsed, r.status_code)

if __name__ == "__main__":
    for n in NODES:
        benchmark(n)
