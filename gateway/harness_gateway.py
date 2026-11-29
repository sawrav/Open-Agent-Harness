"""
gateway/harness_gateway.py
FastAPI mediation layer with metrics, token budgeting, tracing,
and compaction hook.
"""

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

import httpx
import asyncio
import time

from canonicalizer import canonicalize_tools
from metrics import (
    REQUESTS_TOTAL,
    TTFT_SECONDS,
    TOKEN_BUDGET_EXCEEDED,
    ACTIVE_REQUESTS,
    start_metrics,
)
from token_budget import check_budget
from trace import TraceMiddleware, add_trace_headers
from compaction_hook import trigger_compaction

app = FastAPI(title="Open-Agent-Harness Gateway")
app.add_middleware(TraceMiddleware)

VLLM_BASE = "http://localhost:8000/v1"
SEM = asyncio.Semaphore(32)


@app.on_event("startup")
async def startup():
    start_metrics(8002)


@app.post("/v1/chat/completions")
async def chat_completions(req: dict, request: Request):
    framework = request.headers.get("x-framework", "unknown")
    trace_id = getattr(request.state, "trace_id", "unknown")
    REQUESTS_TOTAL.labels(framework=framework).inc()
    async with SEM:
        ACTIVE_REQUESTS.inc()
        try:
            messages = req.get("messages", [])
            ok, tokens = await check_budget(messages)
            if not ok:
                TOKEN_BUDGET_EXCEEDED.inc()
                messages = await trigger_compaction(messages)
                req["messages"] = messages
                ok, tokens = await check_budget(messages)

            tools = req.get("tools", [])
            req["tools"] = canonicalize_tools(tools)

            start = time.time()
            headers = {"Accept": "text/event-stream"}
            add_trace_headers(headers, trace_id)

            async with httpx.AsyncClient(timeout=300) as client:
                resp = await client.post(
                    f"{VLLM_BASE}/chat/completions",
                    json=req,
                    headers=headers,
                )
                if resp.status_code >= 400:
                    raise HTTPException(
                        status_code=resp.status_code,
                        detail=await resp.aread(),
                    )

                first = True

                async def gen():
                    nonlocal first
                    async for chunk in resp.aiter_bytes():
                        if first:
                            TTFT_SECONDS.observe(time.time() - start)
                            first = False
                        yield chunk

                return StreamingResponse(
                    gen(),
                    media_type="text/event-stream",
                )
        finally:
            ACTIVE_REQUESTS.dec()


@app.get("/health")
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8001)
