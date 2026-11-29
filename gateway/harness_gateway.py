"""
gateway/harness_gateway.py
FastAPI mediation layer between agents and vLLM.
"""
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
import httpx
import asyncio
from canonicalizer import canonicalize_tools, build_canonical_prefix

app = FastAPI(title="Open-Agent-Harness Gateway")

VLLM_BASE = "http://localhost:8000/v1"
SEM = asyncio.Semaphore(32)  # dynamic concurrency

@app.post("/v1/chat/completions")
async def chat_completions(req: dict):
    async with SEM:
        # Canonicalize tools
        tools = req.get("tools", [])
        canon_tools = canonicalize_tools(tools)
        req["tools"] = canon_tools

        # Simple token budget check could go here via /v1/tokenize

        async with httpx.AsyncClient(timeout=300) as client:
            try:
                resp = await client.post(
                    f"{VLLM_BASE}/chat/completions",
                    json=req,
                    headers={"Accept": "text/event-stream"}
                )
                if resp.status_code >= 400:
                    raise HTTPException(status_code=resp.status_code, detail=await resp.aread())
                return StreamingResponse(resp.aiter_bytes(), media_type="text/event-stream")
            except httpx.ConnectError:
                raise HTTPException(status_code=503, detail="vLLM unavailable")

@app.get("/health")
async def health():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
