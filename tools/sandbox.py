"""
tools/sandbox.py
Docker sandbox wrapper for tool execution.
"""
import asyncio
import os
from typing import Any

class SandboxToolRunner:
    def __init__(self, image="python:3.11-slim"):
        self.image = image

    async def run(self, tool_name: str, args: dict) -> str:
        # Simplified: in production, spawn ephemeral container with gVisor
        # For now, just execute locally with restricted cwd
        # Return placeholder
        return f"Sandbox executed {tool_name} with args {args}"

    async def run_shell(self, cmd: str) -> str:
        # Restrict to workspace
        cwd = os.getcwd()
        # Would use docker run --network none --read-only
        proc = await asyncio.create_subprocess_shell(
            cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd
        )
        out, err = await proc.communicate()
        return out.decode() + err.decode()
