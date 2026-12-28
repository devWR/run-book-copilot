"""Child-process stand-in for the runbook search server, because a test cannot reach Azure."""

import sys

from core.models import Chunk, IndexedChunk
from fakes import FakeIndex, FakeLlm
from mcp_servers.runbook_search.server import create_server
from mcp_servers.serving import configure_logging, parse_args, run


def build_index() -> FakeIndex:
    index = FakeIndex()
    for i in range(2):
        chunk = Chunk(f"doc#{i}", "doc", i, f"Orders > Section {i}", f"content number {i}")
        index.upsert([IndexedChunk(chunk, [0.0, 0.0, 0.0])])
    return index


def main() -> None:
    configure_logging()
    args = parse_args(sys.argv[1:], prog="stub_runbook_server")
    server = create_server(build_index(), lambda: FakeLlm(max_calls=1), "hybrid", 5)
    run(server, args)


if __name__ == "__main__":
    main()
