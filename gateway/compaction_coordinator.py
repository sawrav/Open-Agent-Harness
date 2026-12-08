"""
Context compaction coordinator with /v1/tokenize probe.
"""

import httpx
import asyncio
from typing import List, Dict


CTX_SIZE = 131072
THRESHOLD = 0.8


async def count_tokens(messages: List[Dict]) -> int:
    # Probe vLLM tokenizer
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.post(
                "http://localhost:8000/v1/tokenize",
                json={"model": "meta-models/Muse-Glimmer-30B", "messages": messages}
            )
            if resp.status_code == 200:
                return resp.json().get("count", 0)
    except Exception:
        pass
    # Fallback estimate
    return sum(len(m.get("content","")) for m in messages) // 4


async def should_compact(messages: List[Dict]) -> bool:
    tokens = await count_tokens(messages)
    return tokens > int(CTX_SIZE * THRESHOLD)


async def compact(messages: List[Dict]) -> List[Dict]:
    # Simple summarization placeholder
    if len(messages) <= 2:
        return messages
    # Keep system + last 5 messages
    return [messages[0]] + messages[-5:]
