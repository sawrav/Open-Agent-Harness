"""
scripts/node_health_check.py
Check vLLM node health and update router.
"""
import requests
import sys

NODES = [
    "http://node-0:8000/health",
    "http://node-1:8000/health",
]

def check():
    healthy = []
    for url in NODES:
        try:
            r = requests.get(url, timeout=2)
            if r.status_code == 200:
                healthy.append(url)
        except:
            pass
    print("Healthy nodes:", healthy)
    return healthy

if __name__ == "__main__":
    check()
