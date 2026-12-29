import re
from types import SimpleNamespace

import pytest
from azure.core.exceptions import HttpResponseError

from adapters.azure.vector_index import (
    AzureVectorIndex,
    IndexOperationError,
    decode_key,
    encode_key,
)
from core.index import RerankError, VectorIndex
from core.models import Chunk, IndexedChunk
from core.settings import SearchSettings
from fakes import FakeIndex


@pytest.mark.parametrize(
    "cid",
    [
        "runbooks/orders-latency.md#0#abcdef012345",
        "public/k8s debug – pods.md#12#0123456789ab",
    ],
)
def test_key_is_valid_and_round_trips(cid):
    key = encode_key(cid)
    assert re.fullmatch(r"[A-Za-z0-9_\-=]+", key)
    assert len(key) <= 1024
    assert decode_key(key) == cid


def test_fake_index_satisfies_protocol():
    chunk = Chunk("d.md#0#abcdef012345", "d.md", 0, "T", "body")
    idx: VectorIndex = FakeIndex()
    idx.ensure_index()
    idx.upsert([IndexedChunk(chunk, [0.0] * 3)])
    assert idx.list_chunk_ids() == {chunk.chunk_id}
    hits = idx.search("q", [0.0] * 3, 5, "hybrid")
    assert [h.chunk_id for h in hits] == [chunk.chunk_id]
    idx.delete([chunk.chunk_id])
    assert idx.list_chunk_ids() == set()


class _StubIndexClient:
    def __init__(self, names: list[str]) -> None:
        self.names = names
        self.deleted: list[str] = []

    def list_index_names(self):
        return iter(self.names)

    def delete_index(self, name: str) -> None:
        self.deleted.append(name)


def _azure_index(client: _StubIndexClient) -> AzureVectorIndex:
    settings = SearchSettings(
        endpoint="https://search.example.com",
        api_key="k",
        index_name="runbooks-eval",
        mode="hybrid",
        top_k=5,
        vector_candidates=50,
    )
    index = AzureVectorIndex(settings, 3)
    index._index_client = client
    return index


def test_drop_index_deletes_existing_index():
    client = _StubIndexClient(["runbooks", "runbooks-eval"])
    _azure_index(client).drop_index()
    assert client.deleted == ["runbooks-eval"]


def test_drop_index_ignores_missing_index():
    client = _StubIndexClient(["runbooks"])
    _azure_index(client).drop_index()
    assert client.deleted == []


def test_failed_index_creation_raises_a_named_error():
    class Rejecting(_StubIndexClient):
        def create_or_update_index(self, index):
            raise HttpResponseError("schema rejected")

    with pytest.raises(IndexOperationError, match="could not create or update index"):
        _azure_index(Rejecting([])).ensure_index()


def test_partly_failed_upload_raises_a_named_error():
    class PartlyFailing:
        def merge_or_upload_documents(self, docs):
            return [
                SimpleNamespace(key="a", succeeded=True),
                SimpleNamespace(key="b", succeeded=False),
            ]

    index = _azure_index(_StubIndexClient([]))
    index._search_client = PartlyFailing()
    chunk = IndexedChunk(Chunk("d.md#0#abcdef012345", "d.md", 0, "T", "body"), [0.0] * 3)
    with pytest.raises(IndexOperationError, match="1 index operations failed"):
        index.upsert([chunk])


def test_fake_index_drop_clears_chunks():
    idx = FakeIndex()
    idx.upsert([IndexedChunk(Chunk("d.md#0#abcdef012345", "d.md", 0, "T", "body"), [0.0] * 3)])
    idx.drop_index()
    assert idx.chunks == {} and idx.dropped


class _StubSearchClient:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def search(self, **kwargs):
        self.calls.append(kwargs)
        return iter([])


def _search_calls(mode: str) -> dict:
    index = _azure_index(_StubIndexClient([]))
    stub = _StubSearchClient()
    index._search_client = stub
    index.search("why slow?", [0.0] * 3, 5, mode)
    return stub.calls[0]


def test_hybrid_search_asks_for_vector_candidates():
    call = _search_calls("hybrid")
    assert call["vector_queries"][0].k_nearest_neighbors == 50
    assert call["top"] == 5
    assert call["search_text"] == "why slow?"


def test_vector_search_asks_for_k_neighbours():
    call = _search_calls("vector")
    assert call["vector_queries"][0].k_nearest_neighbors == 5
    assert call["top"] == 5
    assert call["search_text"] is None


def _reranking_index(client) -> AzureVectorIndex:
    index = _azure_index(_StubIndexClient([]))
    index._search_client = client
    return index


def test_reranked_search_is_hybrid_and_asks_for_errors():
    stub = _StubSearchClient()
    _reranking_index(stub).search_reranked("why slow?", [0.0] * 3, 3)
    [call] = stub.calls
    assert call["query_type"] == "semantic" and call["semantic_error_mode"] == "fail"
    assert call["search_text"] == "why slow?" and call["top"] == 3
    assert call["vector_queries"][0].k_nearest_neighbors == 50


def test_plain_search_does_not_use_the_ranker():
    assert "query_type" not in _search_calls("hybrid")


def test_a_ranker_failure_has_a_name_and_no_message():
    class Failing:
        def search(self, **kwargs):
            raise HttpResponseError("quota used up at https://search.example.com")

    with pytest.raises(RerankError) as failed:
        _reranking_index(Failing()).search_reranked("q", [0.0] * 3, 3)
    assert str(failed.value) == "HttpResponseError"


def test_the_schema_names_the_configuration_that_queries_use():
    schema = _azure_index(_StubIndexClient([]))._schema()
    stub = _StubSearchClient()
    _reranking_index(stub).search_reranked("q", [0.0] * 3, 3)
    names = [c.name for c in schema.semantic_search.configurations]
    assert names == [stub.calls[0]["semantic_configuration_name"]]


def test_the_score_of_a_reranked_chunk_is_the_rankers():
    row = {
        "chunk_id": "a",
        "document_id": "a.md",
        "heading_path": "A",
        "content": "text",
        "context": "",
        "@search.score": 0.016,
        "@search.reranker_score": 2.7,
    }

    class Rows:
        def search(self, **kwargs):
            return [row]

    index = _reranking_index(Rows())
    assert index.search_reranked("q", [0.0] * 3, 3)[0].score == 2.7
    assert index.search("q", [0.0] * 3, 3, "hybrid")[0].score == 0.016


def test_a_slow_ranker_does_not_hold_up_the_answer():
    stub = _StubSearchClient()
    _reranking_index(stub).search_reranked("q", [0.0] * 3, 3)
    [call] = stub.calls
    assert call["read_timeout"] == 3 and call["retry_total"] == 1
