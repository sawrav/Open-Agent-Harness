"""
gateway/canonicalizer.py
Deterministic prompt canonicalization for vLLM prefix cache maximization.
"""
from __future__ import annotations
import json
import hashlib
from typing import List, Dict, Tuple

def canonicalize_tools(tools: List[Dict]) -> List[Dict]:
    if not tools:
        return []
    sorted_tools = sorted(
        tools,
        key=lambda t: t.get("function", {}).get("name", "")
    )
    out = []
    for t in sorted_tools:
        fn = t.get("function", {})
        cleaned = {
            "type": "function",
            "function": {
                "name": fn.get("name", ""),
                "description": (fn.get("description") or "").strip(),
                "parameters": fn.get("parameters", {})
            }
        }
        out.append(cleaned)
    return out

def build_canonical_prefix(system: str, tools: List[Dict], agent_persona: str) -> Tuple[str, int]:
    tools_c = canonicalize_tools(tools)
    tools_json = json.dumps(tools_c, sort_keys=True, separators=(",", ":"))
    prefix = f"{system}\nTOOLS:{tools_json}\nAGENT:{agent_persona}\n"
    # 64-bit hash for routing
    h = hashlib.blake2b(prefix.encode(), digest_size=8).hexdigest()
    return prefix, int(h, 16)

def canonicalize_messages(messages: List[Dict], system_prompt: str, agent_persona: str) -> List[Dict]:
    # Extract tools from first assistant message or from a tools field
    # For simplicity, assume tools are passed separately; here we just return messages unchanged
    # Real implementation would rebuild messages with canonical prefix
    return messages
