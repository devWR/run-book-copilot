#!/usr/bin/env python3
"""Block Claude Code from reading or writing secret files.

Claude Code runs this before Read, Edit and Write calls and sends the call as JSON on stdin.
Exit code 2 blocks the call and shows stderr to the model.
"""
import json
import re
import sys

SECRET = re.compile(r"(^|/)(\.env(\..+)?|.+\.(pem|key))$")
TEMPLATE = re.compile(r"(^|/)\.env\.example$")

call = json.load(sys.stdin)
path = call.get("tool_input", {}).get("file_path", "")

if path and SECRET.search(path) and not TEMPLATE.search(path):
    print(
        f"Blocked: {path} looks like a secret file. Use environment variables or Key Vault.",
        file=sys.stderr,
    )
    sys.exit(2)
