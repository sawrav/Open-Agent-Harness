"""
gateway/compaction_service.py
HTTP service exposing context compaction for gateway.
"""
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict
import httpx
import config

app = FastAPI(title="Compaction Service")

class CompactRequest(BaseModel):
    messages: List[Dict]

async def _summarise(old_text: str) -> str:
    payload = {
        "model": config.VLLM_MODEL,
        "messages": [
            {"role": "system", "content": "Summarise concisely preserving facts."},
            {"role": "user", "content": f"Summarise:\n\n{old_text}"}
        ],
        "max_tokens": 512,
        "stream": False,
    }
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(
            f"{config.VLLM_BASE_URL.rstrip('/v1')}/v1/chat/completions",
            json=payload
        )
        if resp.status_code == 200:
            return resp.json()["choices"][0]["message"]["content"].strip()
    return ""

@app.post("/compact")
async def compact(req: CompactRequest):
    messages = req.messages
    if len(messages) <= 1:
        return {"messages": messages}
    system = messages[0]
    rest = messages[1:]
    # Simple hard truncate for service demo
    keep = 4
    if len(rest) > keep:
        rest = rest[-keep:]
    out = [system] + rest
    return {"messages": out}

@app.get("/health")
async def health():
    return {"status": "ok"}
