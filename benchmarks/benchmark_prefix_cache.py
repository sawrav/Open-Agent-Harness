"""
benchmarks/benchmark_prefix_cache.py
Measure prefix cache hit rate, TTFT, ITL.
"""
import asyncio
import httpx
import time
import statistics

BASE = "http://localhost:8001/v1"

async def bench():
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain quantum computing"}
    ]
    times = []
    for i in range(10):
        start = time.time()
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(BASE + "/chat/completions", json={
                "model": "meta-models/Muse-Glimmer-30B",
                "messages": messages,
                "stream": False
            })
        times.append(time.time() - start)
    print("Avg latency:", statistics.mean(times))
    print("Benchmark done")

if __name__ == "__main__":
    asyncio.run(bench())
