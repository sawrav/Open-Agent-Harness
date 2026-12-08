"""
Integration tests for disaggregated serving.
"""

import json
from pathlib import Path


def test_orchestrator_config():
    from scripts.disaggregated_orchestrator import save_nodes
    nodes = [{"port": 9000, "model": "test"}]
    save_nodes("config/prefill_nodes.json", nodes)
    data = json.loads(Path("config/prefill_nodes.json").read_text())
    assert data[0]["port"] == 9000


def test_prefill_router():
    from router.prefill_aware_router import PrefillAwareRouter
    prefill = [{"port": 9000}]
    decode = [{"port": 10000}]
    router = PrefillAwareRouter(prefill, decode, threshold=2048)
    req = {"input_tokens": 3000, "prefix": "test"}
    out = router.route(req)
    assert out["stage"] == "prefill"
