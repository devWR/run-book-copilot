import argparse
import logging
import os
import sys
from collections.abc import Sequence
from typing import Any, Protocol

_log = logging.getLogger(__name__)


class Runnable(Protocol):
    def run(self, transport: Any, **kwargs: Any) -> None: ...


def parse_args(argv: Sequence[str] | None, prog: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog=prog)
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args(argv)


def configure_logging() -> None:
    # On stdio, stdout is the protocol channel: a stray log line there corrupts it.
    logging.basicConfig(
        stream=sys.stderr,
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        force=True,
    )
    # At INFO the Azure SDK logs full request URLs and every header on each search call.
    logging.getLogger("azure.core.pipeline.policies.http_logging_policy").setLevel(logging.WARNING)


def run(server: Runnable, args: argparse.Namespace) -> None:
    _log.info("starting MCP server on %s transport", args.transport)
    if args.transport == "stdio":
        server.run(transport="stdio")
        return
    # Stateless so no session lives in memory between calls.
    server.run(transport="streamable-http", host=args.host, port=args.port, stateless_http=True)
