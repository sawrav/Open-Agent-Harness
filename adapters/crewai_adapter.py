"""
adapters/crewai_adapter.py
Example adapter for CrewAI to Open-Agent-Harness Gateway.
"""
from crewai import LLM

harness_llm = LLM(
    model="openai/meta-models/Muse-Glimmer-30B",
    base_url="http://localhost:8001/v1",
    api_key="not-needed",
    temperature=0.3
)
