"""Dev tool: call the MCP tools against the running demo stack and print what a model would see."""

import argparse
import asyncio
import json
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path

from mcp import ClientSession, StdioServerParameters, stdio_client

from demo_system.ground_truth import Fault, Signal, load_faults
from mcp_servers.telemetry.limits import Limits

ROOT = Path(__file__).resolve().parents[1]
OVERSIZE_CHARS = Limits().max_result_chars
LOOKBACK_MINUTES = 15
TOOL_BY_KIND = {"promql": "query_metrics", "logql": "search_logs", "traceql": "find_traces"}
DEFAULT_URLS = {
    "TELEMETRY_PROMETHEUS_URL": "http://127.0.0.1:9090",
    "TELEMETRY_LOKI_URL": "http://127.0.0.1:3100",
    "TELEMETRY_TEMPO_URL": "http://127.0.0.1:3200",
}
AZURE_VARIABLES = (
    "AZURE_OPENAI_ENDPOINT",
    "AZURE_OPENAI_API_KEY",
    "AZURE_SEARCH_ENDPOINT",
    "AZURE_SEARCH_API_KEY",
)
# Matches the "trace <id> root=..." lines produced by summarise_traces.
_TRACE_LINE = re.compile(r"^trace ([0-9a-fA-F]{16,32}) ", re.MULTILINE)


def signal_to_call(signal: Signal) -> tuple[str, dict[str, object]]:
    tool = TOOL_BY_KIND.get(signal.kind)
    if tool is None:
        raise ValueError(f"unknown signal kind: {signal.kind!r}")
    return tool, {"query": signal.query, "lookback_minutes": LOOKBACK_MINUTES}


def extract_trace_id(find_traces_text: str) -> str | None:
    match = _TRACE_LINE.search(find_traces_text)
    return match.group(1) if match else None


def format_result(tool: str, arguments: dict[str, object], text: str) -> str:
    flag = f"  <-- OVER {OVERSIZE_CHARS} CHARACTERS" if len(text) > OVERSIZE_CHARS else ""
    return f"=== {tool} {json.dumps(arguments)}\n{text}\n--- {len(text)} characters{flag}\n"


def _text_of(result) -> str:
    text = "\n".join(c.text for c in result.content if hasattr(c, "text"))
    return f"[tool error] {text}" if result.is_error else text


async def _call(session: ClientSession, tool: str, arguments: dict[str, object]) -> str:
    text = _text_of(await session.call_tool(tool, arguments))
    print(format_result(tool, arguments, text))
    return text


def _params(module: str, env: dict[str, str]) -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable, args=["-m", module], env=env, cwd=str(ROOT)
    )


def _base_env() -> dict[str, str]:
    return {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "PYTHONPATH") if k in os.environ}


def _telemetry_env() -> dict[str, str]:
    env = _base_env()
    for name, default in DEFAULT_URLS.items():
        env[name] = os.environ.get(name, default)
    return env


async def check_telemetry(faults: Sequence[Fault]) -> None:
    async with stdio_client(_params("mcp_servers.telemetry", _telemetry_env())) as streams:
        async with ClientSession(streams[0], streams[1]) as session:
            await session.initialize()
            await _call(session, "list_services", {})
            trace_id: str | None = None
            for fault in faults:
                print(f"##### fault {fault.id}: {fault.switch} ({fault.service})\n")
                for signal in fault.proving_signals:
                    print(f"# signal {signal.name}")
                    tool, arguments = signal_to_call(signal)
                    text = await _call(session, tool, arguments)
                    if tool == "find_traces" and trace_id is None:
                        trace_id = extract_trace_id(text)
            if trace_id:
                await _call(session, "get_trace", {"trace_id": trace_id})
            else:
                print("no trace id found in any find_traces result; get_trace skipped\n")


async def check_runbooks(faults: Sequence[Fault]) -> None:
    missing = [name for name in AZURE_VARIABLES if not os.environ.get(name)]
    if missing:
        print(f"skipping search_runbooks, missing environment variables: {', '.join(missing)}")
        return
    env = _base_env()
    env.update({name: os.environ[name] for name in AZURE_VARIABLES})
    async with stdio_client(_params("mcp_servers.runbook_search", env)) as streams:
        async with ClientSession(streams[0], streams[1]) as session:
            await session.initialize()
            for fault in faults:
                print(f"##### runbooks for fault {fault.id}\n")
                await _call(session, "search_runbooks", {"query": fault.symptom_question})


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m mcp_servers.live_check",
        description="Call the MCP tools against the demo stack and print what a model would see.",
    )
    parser.add_argument("--fault", type=int, help="check one fault id (default: all)")
    parser.add_argument("--no-runbooks", action="store_true", help="skip search_runbooks")
    args = parser.parse_args(argv)
    faults = load_faults()
    if args.fault is not None:
        faults = [f for f in faults if f.id == args.fault]
        if not faults:
            parser.error(f"no fault with id {args.fault}")

    async def run() -> None:
        await check_telemetry(faults)
        if not args.no_runbooks:
            await check_runbooks(faults)

    asyncio.run(run())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
