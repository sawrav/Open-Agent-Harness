"""
gateway/token_budget.py
Token budgeting via vLLM /v1/tokenize probe.
"""
import httpx
import config

VLLM_BASE = config.VLLM_BASE_URL.rstrip("/v1")
CTX_SIZE = config.CTX_SIZE
THRESHOLD = 0.9

async def count_tokens(text: str) -> int:
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.post(
                f"{VLLM_BASE}/v1/tokenize",
                json={"model": config.VLLM_MODEL, "prompt": text}
            )
            if resp.status_code == 200:
                data = resp.json()
                return len(data.get("tokens", []))
    except Exception:
        pass
    return len(text) // config.CHARS_PER_TOKEN

async def check_budget(messages):
    # Rough estimate: concatenate all content
    text = " ".join(m.get("content", "") for m in messages)
    tokens = await count_tokens(text)
    return tokens <= int(CTX_SIZE * THRESHOLD), tokens
