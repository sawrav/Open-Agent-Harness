"""
adapters/strands_adapter.py
Example adapter for AWS Strands to Open-Agent-Harness Gateway.
"""
from strands_agents.models import OpenAIModel

vllm_model = OpenAIModel(
    model_id="meta-models/Muse-Glimmer-30B",
    client_args={
        "base_url": "http://localhost:8001/v1",
        "api_key": "not-needed"
    },
    params={
        "temperature": 0.2,
        "max_tokens": 4096,
        "extra_body": {"enable_thinking": True}
    }
)
