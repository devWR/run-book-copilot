import argparse
import logging
import os
import sys
from collections.abc import Sequence
from typing import Any, Protocol

_log = logging.getLogger(__name__)

# The client kills a stdio server 2 seconds after closing its stdin, so the flush must end before.
FLUSH_TIMEOUT_S = 1.5


class Runnable(Protocol):
    def run(self, transport: Any, **kwargs: Any) -> None: ...


def _port(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a whole number") from None
    if not 1 <= value <= 65535:
        raise argparse.ArgumentTypeError("must be between 1 and 65535")
    return value


def parse_args(argv: Sequence[str] | None, prog: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog=prog)
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=_port, default=8000)
    return parser.parse_args(argv)


def configure_logging() -> None:
    # On stdio, stdout is the protocol channel: a stray log line there corrupts it.
    level = os.environ.get("LOG_LEVEL", "INFO").upper()
    if level not in logging.getLevelNamesMapping():
        print("LOG_LEVEL must be a standard logging level such as INFO", file=sys.stderr)
        raise SystemExit(2)
    logging.basicConfig(
        stream=sys.stderr,
        level=level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        force=True,
    )
    # At INFO the Azure SDK logs full request URLs and headers, and httpx logs every backend URL.
    for noisy in ("azure.core.pipeline.policies.http_logging_policy", "httpx", "httpx2"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def run(server: Runnable, args: argparse.Namespace) -> None:
    _log.info("starting MCP server on %s transport", args.transport)
    if args.transport == "stdio":
        server.run(transport="stdio")
        return
    # Stateless so no session lives in memory between calls.
    server.run(transport="streamable-http", host=args.host, port=args.port, stateless_http=True)
