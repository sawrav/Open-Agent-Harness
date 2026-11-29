"""
router/prefix_router.py
Prefix-aware consistent hashing router for vLLM cluster.
"""
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
import httpx
import hashlib
import asyncio

app = FastAPI(title="Prefix-Aware Router")

# Upstreams can be configured via env
UPSTREAMS = [
    "http://node-a:8000/v1",
    "http://node-b:8000/v1",
]

def hash_prefix(prefix: str) -> int:
    h = hashlib.blake2b(prefix.encode(), digest_size=8).digest()
    return int.from_bytes(h, "big")

def choose_node(prefix: str) -> str:
    idx = hash_prefix(prefix) % len(UPSTREAMS)
    return UPSTREAMS[idx]

@app.post("/v1/chat/completions")
async def route(req: dict):
    # Extract a simple prefix hint from messages
    messages = req.get("messages", [])
    system = ""
    for m in messages:
        if m.get("role") == "system":
            system = m.get("content", "")
            break
    tools = req.get("tools", [])
    # Build a lightweight prefix string
    prefix_str = system + str(tools)
    target = choose_node(prefix_str)
    async with httpx.AsyncClient(timeout=300) as client:
        try:
            resp = await client.post(
                f"{target}/chat/completions",
                json=req,
                headers={"Accept": "text/event-stream"}
            )
            return StreamingResponse(resp.aiter_bytes(), media_type="text/event-stream")
        except httpx.ConnectError:
            # Simple failover to next node
            alt = UPSTREAMS[(hash_prefix(prefix_str) + 1) % len(UPSTREAMS)]
            async with httpx.AsyncClient(timeout=300) as c2:
                resp2 = await c2.post(f"{alt}/chat/completions", json=req)
                return StreamingResponse(resp2.aiter_bytes(), media_type="text/event-stream")

@app.get("/health")
async def health():
    return {"status": "ok", "upstreams": UPSTREAMS}
