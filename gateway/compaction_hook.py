"""
gateway/compaction_hook.py
Integrate context compaction when token budget exceeded.
"""
import httpx
import config

async def trigger_compaction(messages):
    # Simplified: call existing context manager compaction via HTTP endpoint
    # In real deployment, this would invoke the same summarisation logic
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            # Placeholder: assume a /compact endpoint exists
            resp = await client.post(
                f"{config.VLLM_BASE_URL.replace('/v1','')}/compact",
                json={"messages": messages}
            )
            if resp.status_code == 200:
                return resp.json().get("messages", messages)
    except Exception:
        pass
    return messages
