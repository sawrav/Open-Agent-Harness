"""
tests/test_sandbox_integration.py
Integration tests for sandbox isolation.
"""
import subprocess
import os
import tempfile

def test_bash_tool_isolation():
    # Run a simple command inside sandbox
    result = subprocess.run(
        ["python", "-m", "tools.sandbox", "bash", "echo hello"],
        capture_output=True, text=True
    )
    assert result.returncode == 0
    assert "hello" in result.stdout

def test_file_write_restriction():
    # Attempt to write outside allowed dir should fail
    with tempfile.TemporaryDirectory() as tmp:
        # Sandbox should restrict writes to workspace
        result = subprocess.run(
            ["python", "-m", "tools.sandbox", "bash", f"touch {tmp}/test.txt"],
            capture_output=True, text=True
        )
        # Expect failure or no file created
        assert not os.path.exists(os.path.join(tmp, "test.txt")) or result.returncode != 0

if __name__ == "__main__":
    test_bash_tool_isolation()
    test_file_write_restriction()
    print("Sandbox tests passed")
