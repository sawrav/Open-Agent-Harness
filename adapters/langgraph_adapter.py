"""
adapters/langgraph_adapter.py
Example adapter for LangGraph to Open-Agent-Harness Gateway.
"""
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="meta-models/Muse-Glimmer-30B",
    base_url="http://localhost:8001/v1",
    api_key="not-needed",
    streaming=True,
    model_kwargs={"extra_body": {"enable_thinking": True}}
)
