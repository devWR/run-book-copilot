import anyio
import pytest
from mcp.client import Client

from core.models import Chunk, IndexedChunk
from fakes import FakeIndex, FakeLlm
from mcp_servers.runbook_search.__main__ import main
from mcp_servers.runbook_search.server import (
    MAX_QUERY_CHARS,
    MAX_RESULT_CHARS,
    MAX_TOP_K,
    create_server,
)


def make_index(count: int) -> FakeIndex:
    index = FakeIndex()
    for i in range(count):
        chunk = Chunk(
            chunk_id=f"doc#{i}",
            document_id="doc",
            number=i,
            heading_path=f"Orders > Section {i}",
            content=f"content number {i}",
            context="Last reviewed: 2026-01-02",
        )
        index.upsert([IndexedChunk(chunk, [0.0, 0.0, 0.0])])
    return index


class Factory:
    def __init__(self, max_calls: int = 1) -> None:
        self.max_calls = max_calls
        self.made: list[FakeLlm] = []

    def __call__(self) -> FakeLlm:
        llm = FakeLlm(max_calls=self.max_calls)
        self.made.append(llm)
        return llm


def call(index, factory, args, default_top_k=5):
    server = create_server(index, factory, "hybrid", default_top_k)

    async def run():
        async with Client(server) as mcp_client:
            return await mcp_client.call_tool("search_runbooks", args)

    return anyio.run(run)


def text(result) -> str:
    return "".join(block.text for block in result.content)


def block_count(result) -> int:
    return text(result).count("chunk_id:")


def test_top_k_is_capped_at_8():
    result = call(make_index(12), Factory(), {"query": "q", "top_k": 50})
    assert MAX_TOP_K == 8
    assert not result.is_error
    assert block_count(result) == 8


def test_default_top_k_comes_from_settings():
    result = call(make_index(12), Factory(), {"query": "q"}, default_top_k=3)
    assert block_count(result) == 3


def test_each_call_makes_one_embedding_call_with_a_fresh_client():
    factory = Factory()
    index = make_index(2)
    call(index, factory, {"query": "a"})
    call(index, factory, {"query": "b"})
    assert len(factory.made) == 2
    assert [llm.calls for llm in factory.made] == [1, 1]
    assert factory.made[0].embedded == [["a"]]


def test_block_has_chunk_id_heading_last_reviewed_score_and_content():
    out = text(call(make_index(1), Factory(), {"query": "q"}))
    assert "chunk_id: doc#0" in out
    assert "heading_path: Orders > Section 0" in out
    assert "Last reviewed: 2026-01-02" in out
    assert "score: 1.0" in out
    assert "content number 0" in out


@pytest.mark.parametrize("args", [{"query": "q", "top_k": 0}, {"query": "q", "top_k": -3}])
def test_top_k_zero_and_negative_are_error_results(args):
    factory = Factory()
    result = call(make_index(2), factory, args)
    assert result.is_error
    assert factory.made == []


def test_blank_query_is_error_result():
    factory = Factory()
    result = call(make_index(2), factory, {"query": "   "})
    assert result.is_error
    assert factory.made == []


def test_azure_failure_is_error_result_with_type_and_no_endpoint():
    class AzureDown(Exception):
        pass

    class BrokenIndex(FakeIndex):
        def search(self, text, vector, k, mode):
            raise AzureDown("failed calling https://search.example.com/indexes")

    result = call(BrokenIndex(), Factory(), {"query": "q"})
    assert result.is_error
    assert "AzureDown" in text(result)
    assert "search.example.com" not in text(result)


def test_call_limit_exceeded_is_error_result():
    result = call(make_index(2), Factory(max_calls=0), {"query": "q"})
    assert result.is_error
    assert "CallLimitExceeded" in text(result)


def test_missing_azure_variable_returns_2_with_name_on_stderr_and_empty_stdout(capsys):
    assert main(["--transport", "stdio"], env={}) == 2
    captured = capsys.readouterr()
    assert "missing environment variable AZURE_OPENAI_" in captured.err
    assert captured.out == ""


def test_query_over_the_length_cap_is_error_result_without_embedding():
    factory = Factory()
    result = call(make_index(2), factory, {"query": "a" * (MAX_QUERY_CHARS + 1)})
    assert result.is_error
    assert str(MAX_QUERY_CHARS) in text(result)
    assert factory.made == []
    assert not call(make_index(2), Factory(), {"query": "a" * MAX_QUERY_CHARS}).is_error


def test_oversize_result_drops_whole_trailing_chunks_and_says_so():
    index = FakeIndex()
    for i in range(5):
        chunk = Chunk(f"doc#{i}", "doc", i, f"H{i}", "y" * 3000, "")
        index.upsert([IndexedChunk(chunk, [0.0, 0.0, 0.0])])
    out = text(call(index, Factory(), {"query": "q", "top_k": 5}))
    assert len(out) <= MAX_RESULT_CHARS
    kept = out.count("chunk_id:")
    assert 1 <= kept < 5
    for i in range(kept):
        assert out.count(f"chunk_id: doc#{i}") == 1
        assert "y" * 3000 in out
    assert f"{5 - kept} more chunks left out" in out


def test_clamping_top_k_is_announced():
    out = text(call(make_index(12), Factory(), {"query": "q", "top_k": 50}))
    assert out.startswith("top_k clamped to 8\n")
    assert "clamped" not in text(call(make_index(12), Factory(), {"query": "q", "top_k": 8}))


def test_a_first_chunk_that_alone_exceeds_the_cap_is_cut_with_a_note():
    index = FakeIndex()
    index.upsert([IndexedChunk(Chunk("doc#0", "doc", 0, "H", "y" * 20000, ""), [0.0, 0.0, 0.0])])
    out = text(call(index, Factory(), {"query": "q"}))
    assert len(out) <= MAX_RESULT_CHARS
    assert "chunk_id: doc#0" in out
    assert "[chunk cut at " in out


def test_a_configured_default_above_the_ceiling_is_clamped_silently():
    out = text(call(make_index(12), Factory(), {"query": "q"}, default_top_k=20))
    assert out.count("chunk_id:") == 8
    assert "clamped" not in out
