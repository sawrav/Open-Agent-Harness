"""
gateway/trace.py
Tracing middleware for requests.
"""

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
import uuid


class TraceMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        trace_id = request.headers.get("x-trace-id", str(uuid.uuid4()))
        request.state.trace_id = trace_id
        response = await call_next(request)
        return response


def add_trace_headers(headers: dict, trace_id: str):
    headers["x-trace-id"] = trace_id
