import base64
import json
from collections.abc import Iterable, Sequence
from typing import Any

from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import AzureError, HttpResponseError
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    HnswAlgorithmConfiguration,
    SearchableField,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    SemanticConfiguration,
    SemanticField,
    SemanticPrioritizedFields,
    SemanticSearch,
    SimpleField,
    VectorSearch,
    VectorSearchProfile,
)
from azure.search.documents.models import VectorizedQuery

from core.index import IndexStats, RerankError
from core.models import IndexedChunk, SearchHit, SearchMode
from core.settings import SearchSettings
from core.tracing import span

_PROFILE = "hnsw-default"
_ALGORITHM = "hnsw"
_SEMANTIC = "semantic-default"
_BATCH = 500


def encode_key(chunk_id: str) -> str:
    # Search keys allow only letters, digits, "_", "-" and "="; chunk ids contain "/" and "#".
    return base64.urlsafe_b64encode(chunk_id.encode("utf-8")).decode("ascii")


def decode_key(key: str) -> str:
    return base64.urlsafe_b64decode(key.encode("ascii")).decode("utf-8")


class IndexOperationError(RuntimeError):
    pass


class AzureVectorIndex:
    def __init__(self, settings: SearchSettings, embedding_dimensions: int) -> None:
        # AWS: Amazon OpenSearch Service (k-NN plus BM25), or Bedrock Knowledge Bases
        credential = AzureKeyCredential(settings.api_key.get_secret_value())
        self._name = settings.index_name
        self._vector_candidates = settings.vector_candidates
        self._rerank_timeout_s = settings.rerank_timeout_s
        self._dimensions = embedding_dimensions
        self._index_client = SearchIndexClient(settings.endpoint, credential)
        self._search_client = SearchClient(settings.endpoint, settings.index_name, credential)

    def _schema(self) -> SearchIndex:
        return SearchIndex(
            name=self._name,
            fields=[
                SimpleField(name="key", type=SearchFieldDataType.String, key=True),
                SimpleField(name="chunk_id", type=SearchFieldDataType.String, filterable=True),
                SimpleField(name="document_id", type=SearchFieldDataType.String, filterable=True),
                SearchableField(name="heading_path", type=SearchFieldDataType.String),
                SearchableField(name="content", type=SearchFieldDataType.String),
                SearchableField(name="context", type=SearchFieldDataType.String),
                SearchField(
                    name="vector",
                    type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                    searchable=True,
                    vector_search_dimensions=self._dimensions,
                    vector_search_profile_name=_PROFILE,
                ),
            ],
            vector_search=VectorSearch(
                algorithms=[HnswAlgorithmConfiguration(name=_ALGORITHM)],
                profiles=[
                    VectorSearchProfile(name=_PROFILE, algorithm_configuration_name=_ALGORITHM)
                ],
            ),
            # Costs nothing until a query asks for it.
            semantic_search=SemanticSearch(
                configurations=[
                    SemanticConfiguration(
                        name=_SEMANTIC,
                        prioritized_fields=SemanticPrioritizedFields(
                            title_field=SemanticField(field_name="heading_path"),
                            content_fields=[
                                SemanticField(field_name="content"),
                                SemanticField(field_name="context"),
                            ],
                        ),
                    )
                ]
            ),
        )

    def drop_index(self) -> None:
        if self._name in set(self._index_client.list_index_names()):
            self._index_client.delete_index(self._name)

    def ensure_index(self, recreate: bool = False) -> None:
        if recreate:
            self.drop_index()
        try:
            self._index_client.create_or_update_index(self._schema())
        except HttpResponseError as e:
            raise IndexOperationError(
                f"could not create or update index '{self._name}' "
                f"(schema change?); re-run ingestion with --recreate: {e.message}"
            ) from e

    def upsert(self, chunks: Sequence[IndexedChunk]) -> None:
        docs = [
            {
                "key": encode_key(c.chunk.chunk_id),
                "chunk_id": c.chunk.chunk_id,
                "document_id": c.chunk.document_id,
                "heading_path": c.chunk.heading_path,
                "content": c.chunk.content,
                "context": c.chunk.context,
                "vector": c.vector,
            }
            for c in chunks
        ]
        for i in range(0, len(docs), _BATCH):
            self._check(self._search_client.merge_or_upload_documents(docs[i : i + _BATCH]))

    def delete(self, chunk_ids: Iterable[str]) -> None:
        keys = [{"key": encode_key(cid)} for cid in chunk_ids]
        for i in range(0, len(keys), _BATCH):
            self._check(self._search_client.delete_documents(keys[i : i + _BATCH]))

    def list_chunk_ids(self) -> set[str]:
        results = self._search_client.search(search_text="*", select=["chunk_id"])
        return {r["chunk_id"] for r in results}

    def search(self, text: str, vector: list[float], k: int, mode: SearchMode) -> list[SearchHit]:
        return self._search(text, vector, k, mode, {})

    def search_reranked(self, text: str, vector: list[float], k: int) -> list[SearchHit]:
        options = {
            "query_type": "semantic",
            "semantic_configuration_name": _SEMANTIC,
            # The default returns results in the old order when the ranker fails, without an error.
            "semantic_error_mode": "fail",
            # The plain search is waiting, so do not sit through the SDK's ten retries. Azure's own
            # maximum wait cannot be combined with "fail".
            "read_timeout": self._rerank_timeout_s,
            "retry_total": 1,
            # A slow reply is not tried again; a failed connection is.
            "retry_read": 0,
        }
        try:
            return self._search(text, vector, k, "hybrid", options)
        except AzureError as e:
            # Only the type: the message can hold the endpoint.
            raise RerankError(type(e).__name__) from e

    def _search(
        self, text: str, vector: list[float], k: int, mode: SearchMode, options: dict[str, Any]
    ) -> list[SearchHit]:
        # Hybrid fuses ranks, so the vector side needs more candidates than the results returned.
        neighbours = self._vector_candidates if mode == "hybrid" else k
        attributes = {
            "gen_ai.operation.name": "retrieval",
            "gen_ai.retrieval.query.text": text,
            "copilot.search.mode": mode,
            "copilot.search.top_k": k,
            "copilot.search.rerank": bool(options),
        }
        # The results are lazy, so the span stays open until they are all read.
        with span("search runbooks", "retriever", attributes) as current:
            vector_query = VectorizedQuery(
                vector=vector, k_nearest_neighbors=neighbours, fields="vector"
            )
            results = self._search_client.search(
                search_text=text if mode == "hybrid" else None,
                vector_queries=[vector_query],
                top=k,
                select=["chunk_id", "document_id", "heading_path", "content", "context"],
                **options,
            )
            hits = [
                SearchHit(
                    chunk_id=r["chunk_id"],
                    document_id=r["document_id"],
                    heading_path=r["heading_path"],
                    content=r["content"],
                    score=float(r["@search.reranker_score" if options else "@search.score"]),
                    context=r.get("context") or "",
                )
                for r in results
            ]
            documents = [{"id": h.chunk_id, "score": h.score} for h in hits]
            current.set_attribute("gen_ai.retrieval.documents", json.dumps(documents))
            if hits:
                current.set_attribute("copilot.top_score", hits[0].score)
            return hits

    def stats(self) -> IndexStats:
        s = self._index_client.get_index_statistics(self._name)
        get = s.get if isinstance(s, dict) else lambda k, d=0: getattr(s, k, d)
        # The statistics endpoint lags minutes behind writes; the document count call does not.
        return IndexStats(
            document_count=int(self._search_client.get_document_count()),
            storage_bytes=int(get("storage_size", 0)),
            vector_bytes=int(get("vector_index_size", 0)),
        )

    @staticmethod
    def _check(results) -> None:
        failed = [r.key for r in results if not r.succeeded]
        if failed:
            raise IndexOperationError(f"{len(failed)} index operations failed")
