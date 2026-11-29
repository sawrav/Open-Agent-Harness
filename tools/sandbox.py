"""
tools/sandbox.py
Simple sandbox wrapper for bash tool execution.
"""
import subprocess
import sys
import os

ALLOWED_BASE = "/workspace"

def run_bash(cmd):
    # Basic sandbox: restrict cwd
    os.chdir(ALLOWED_BASE)
    result = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    return result.stdout, result.stderr, result.returncode

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: sandbox.py bash <command>")
        sys.exit(1)
    tool = sys.argv[1]
    cmd = sys.argv[2]
    if tool == "bash":
        out, err, code = run_bash(cmd)
        print(out)
        sys.exit(code)
    else:
        print("Unsupported tool")
        sys.exit(1)
