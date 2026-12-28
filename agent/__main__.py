import argparse
import os
import sys
from collections.abc import Mapping, Sequence

import anyio

from agent.mcp_client import McpConnectError
from agent.run import format_steps, run_question
from core.settings import SettingsError, load_settings
from core.tracing import configure_tracing, flush_tracing
from mcp_servers.serving import configure_logging

QUOTE_CHARS = 120
FLUSH_TIMEOUT_S = 5.0


def main(argv: Sequence[str] | None = None, env: Mapping[str, str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m agent")
    parser.add_argument("question")
    parser.add_argument("--servers", help="comma-separated server names (default: all)")
    args = parser.parse_args(argv)
    env = os.environ if env is None else env
    if not args.question.strip():
        print("the question must not be blank", file=sys.stderr)
        return 2
    try:
        settings = load_settings(env=env)
    except SettingsError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    configure_tracing("runbook-copilot-agent", env)
    try:
        servers = [n.strip() for n in args.servers.split(",")] if args.servers else None

        async def go():
            return await run_question(args.question, settings, servers=servers, env=env)

        try:
            result = anyio.run(go)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        except McpConnectError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        except Exception as exc:
            # Type only: provider errors carry endpoints and request details.
            print(f"run failed: {type(exc).__name__}", file=sys.stderr)
            return 1

        print(format_steps(result))
        answer = result.answer
        print(f"\n{answer.answer}")
        for c in answer.citations:
            print(f"  [{c.chunk_id}] {c.quote[:QUOTE_CHARS]}")
        print(
            f"\nstop: {result.stop_reason}  model calls: {result.model_calls}  "
            f"tokens: {result.total_tokens}  seconds: {result.wall_seconds:.1f}"
        )
        if result.trace_id:
            print(f"trace: {result.trace_id}")
        return 0
    finally:
        # Also after Ctrl+C: the finished spans show where the run was.
        flush_tracing(FLUSH_TIMEOUT_S)


if __name__ == "__main__":
    configure_logging()
    raise SystemExit(main())
