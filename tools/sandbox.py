"""
tools/sandbox.py
Simple sandbox wrapper for bash tool execution.
"""
import subprocess
import sys
import os
import re

ALLOWED_BASE = "/workspace" if os.path.isdir("/workspace") else os.getcwd()
ALLOWED_BASE_ABS = os.path.abspath(ALLOWED_BASE)


def _path_outside_allowed(path: str) -> bool:
    try:
        abs_path = os.path.abspath(path)
        common = os.path.commonpath([ALLOWED_BASE_ABS, abs_path])
        return common != ALLOWED_BASE_ABS
    except ValueError:
        return True


def _contains_forbidden_path(cmd: str) -> bool:
    # crude extraction of absolute paths from the command string
    for m in re.finditer(r'(/[^ \t\n"\'`]+)', cmd):
        p = m.group(1).split('=')[0].strip()
        # strip trailing punctuation
        p = p.rstrip(';,|&')
        if os.path.isabs(p) and _path_outside_allowed(p):
            return True
    return False


def run_bash(cmd):
    # Basic sandbox: restrict cwd and block absolute paths outside ALLOWED_BASE
    if _contains_forbidden_path(cmd):
        return "", f"Access denied: path outside {ALLOWED_BASE}", 1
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
