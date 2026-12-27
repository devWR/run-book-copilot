#!/usr/bin/env python3
"""Block Claude Code from reading or writing secret files.

Claude Code runs this before file tools and sends the call as JSON on stdin.
Exit code 2 blocks the call and shows stderr to the model.
Any other exit code lets the call through, so every failure path here exits 2.

The patterns mirror the secret entries in .gitignore. Change both together.
A Grep over a whole directory cannot be blocked here, because it names no file.
"""
import json
import os
import re
import sys

# Matching is done on lower-case paths with forward slashes, because macOS and
# Windows file systems ignore case and Windows uses backslashes.
SECRET_NAME = re.compile(r"^(\.env(\..+)?|.*\.(pem|key|pfx|p12|tfvars)|.*\.tfvars\.json)$")
TEMPLATE_NAME = re.compile(r"^\.env\.example$")
SECRET_DIR = re.compile(r"(^|/)secrets/")
# A glob names no single file, so block it when it mentions a secret file type.
SECRET_GLOB = re.compile(r"\.env|\.pem|\.key|\.pfx|\.p12|\.tfvars|(^|/)secrets/")
PATH_KEYS = ("file_path", "notebook_path", "path")


def normalize(path):
    return path.replace("\\", "/").lower()


def is_secret(path):
    # Check the path as written and the real target, so a symlink to .env is caught.
    for candidate in {path, os.path.realpath(path)}:
        text = normalize(candidate)
        name = text.rsplit("/", 1)[-1]
        if TEMPLATE_NAME.match(name):
            continue
        if SECRET_NAME.match(name) or SECRET_DIR.search(text):
            return True
    return False


def is_secret_glob(pattern):
    text = normalize(pattern)
    return bool(SECRET_GLOB.search(text)) and ".env.example" not in text


def blocked_target(tool_input):
    for key in PATH_KEYS:
        value = tool_input.get(key)
        if isinstance(value, str) and value and is_secret(value):
            return value
    glob = tool_input.get("glob")
    if isinstance(glob, str) and glob and is_secret_glob(glob):
        return glob
    return None


def main():
    try:
        call = json.load(sys.stdin)
        tool_input = call["tool_input"]
        if not isinstance(tool_input, dict):
            raise ValueError("tool_input is not an object")
        target = blocked_target(tool_input)
    except Exception:
        print("Blocked: the secrets hook could not read this tool call.", file=sys.stderr)
        return 2
    if target is not None:
        print(
            f"Blocked: {target} looks like a secret file. Use environment variables or Key Vault.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
