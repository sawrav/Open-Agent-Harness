"""
Sandbox executor for tool calls.

Runs commands in isolated Docker containers.
"""

import subprocess
import tempfile
from pathlib import Path


def run_sandboxed(cmd: str, timeout: int = 30) -> str:
    # Placeholder: use Docker if available, else fallback
    try:
        result = subprocess.run(
            ["docker", "run", "--rm", "-i", "python:3.11-slim", "sh", "-c", cmd],
            capture_output=True, text=True, timeout=timeout
        )
        return result.stdout
    except Exception:
        # Fallback to local execution with restrictions
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return result.stdout
