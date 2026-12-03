"""
Benchmark disaggregated prefill/decode.

Measures ITL during large prefill.
"""

import time
import json
import httpx


PREFILL_URL = "http://localhost:9000/v1/chat/completions"
DECODE_URL = "http://localhost:10000/v1/chat/completions"


def benchmark():
    messages = [
        {"role": "system", "content": "You are helpful." * 500},
        {"role": "user", "content": "A" * 15000}
    ]
    payload = {
        "model": "meta-models/Muse-Glimmer-30B",
        "messages": messages,
        "stream": True
    }
    start = time.time()
    with httpx.stream("POST", PREFILL_URL, json=payload, timeout=120) as r:
        tokens = 0
        itls = []
        last = start
        for line in r.iter_lines():
            if not line:
                continue
            tokens += 1
            now = time.time()
            itls.append(now - last)
            last = now
    elapsed = time.time() - start
    print(json.dumps({
        "tokens": tokens,
        "elapsed": elapsed,
        "avg_itl": sum(itls)/len(itls) if itls else 0
    }))


if __name__ == "__main__":
    benchmark()
