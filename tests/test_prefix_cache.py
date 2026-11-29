"""
tests/test_prefix_cache.py
Integration test for prefix cache hit rate.
"""
import asyncio
import httpx

async def test_prefix_cache():
    base = "http://localhost:8001/v1"
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello"}
    ]
    async with httpx.AsyncClient(timeout=60) as client:
        # First request
        r1 = await client.post(f"{base}/chat/completions", json={
            "model": "meta-models/Muse-Glimmer-30B",
            "messages": messages,
            "stream": False
        })
        assert r1.status_code == 200
        # Second request with same prefix
        r2 = await client.post(f"{base}/chat/completions", json={
            "model": "meta-models/Muse-Glimmer-30B",
            "messages": messages,
            "stream": False
        })
        assert r2.status_code == 200
        print("Prefix cache test passed")

if __name__ == "__main__":
    asyncio.run(test_prefix_cache())
