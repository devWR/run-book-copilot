import re

import pytest

from adapters.azure.vector_index import decode_key, encode_key
from core.index import VectorIndex
from core.models import Chunk, IndexedChunk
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
