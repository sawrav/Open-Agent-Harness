"""
router/prefix_router.py
Prefix-aware consistent hashing router with metrics and health checks.
"""
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
import httpx
import hashlib
import asyncio
from metrics import ROUTING_TOTAL, AFFINITY_HITS, LATENCY, start_http_server

app = FastAPI(title="Prefix-Aware Router")

UPSTREAMS = [
    "http://node-a:8000/v1",
    "http://node-b:8000/v1",
]

HEALTH = {u: True for u in UPSTREAMS}

@app.on_event("startup")
async def startup():
    start_http_server(8003)

def hash_prefix(prefix: str) -> int:
    h = hashlib.blake2b(prefix.encode(), digest_size=8).digest()
    return int.from_bytes(h, "big")

def choose_node(prefix: str) -> str:
    idx = hash_prefix(prefix) % len(UPSTREAMS)
    # Simple health fallback
    node = UPSTREAMS[idx]
    if not HEALTH.get(node, False):
        # find next healthy
        for i in range(len(UPSTREAMS)):
            cand = UPSTREAMS[(idx + i) % len(UPSTREAMS)]
            if HEALTH.get(cand):
                node = cand
                break
    return node

async def health_check():
    while True:
        async with httpx.AsyncClient(timeout=5) as client:
            for u in UPSTREAMS:
                try:
                    r = await client.get(f"{u}/health")
                    HEALTH[u] = r.status_code == 200
                except Exception:
                    HEALTH[u] = False
        await asyncio.sleep(10)

@app.on_event("startup")
async def bg():
    asyncio.create_task(health_check())

@app.post("/v1/chat/completions")
async def route(req: dict):
    messages = req.get("messages", [])
    system = ""
    for m in messages:
        if m.get("role") == "system":
            system = m.get("content", "")
            break
    prefix_str = system + str(req.get("tools", []))
    target = choose_node(prefix_str)
    ROUTING_TOTAL.labels(node=target).inc()
    AFFINITY_HITS.inc()
    
    async with httpx.AsyncClient(timeout=300) as client:
        try:
            resp = await client.post(
                f"{target}/chat/completions",
                json=req,
                headers={"Accept": "text/event-stream"}
            )
            return StreamingResponse(resp.aiter_bytes(), media_type="text/event-stream")
        except Exception:
            # failover
            alt = [u for u in UPSTREAMS if u != target and HEALTH.get(u)]
            if not alt:
                raise
            target = alt[0]
            resp2 = await client.post(f"{target}/chat/completions", json=req)
            return StreamingResponse(resp2.aiter_bytes(), media_type="text/event-stream")

@app.get("/health")
async def health():
    return {"status": "ok", "upstreams": HEALTH}
