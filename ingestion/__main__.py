import argparse

from adapters.azure.llm_client import LlmClient, build_sdk_client
from adapters.azure.vector_index import AzureVectorIndex
from core.settings import load_settings
from ingestion.pipeline import ingest


def main() -> None:
    parser = argparse.ArgumentParser(description="Index corpus/docs into Azure AI Search.")
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="delete and recreate the index (needed after a schema or embedding change)",
    )
    args = parser.parse_args()

    settings = load_settings()
    oai = settings.azure_openai
    llm = LlmClient(
        build_sdk_client(oai),
        oai.chat_deployment,
        oai.embedding_deployment,
        oai.embedding_dimensions,
        max_calls=settings.limits.ingestion_max_calls,
    )
    index = AzureVectorIndex(settings.search, oai.embedding_dimensions)
    index.ensure_index(recreate=args.recreate)

    report = ingest(
        settings.ingestion.corpus_dir,
        llm,
        index,
        settings.chunking,
        settings.ingestion.embed_batch_size,
    )
    stats = index.stats()
    print(f"documents: {report.documents}")
    print(f"chunks: {report.chunks}")
    print(f"upserted: {report.upserted}")
    print(f"deleted: {report.deleted}")
    print(f"llm_calls: {report.llm_calls}")
    # Storage sizes lag behind writes by minutes on the Free tier; re-run later to see them.
    print(f"index_documents: {stats.document_count}")
    print(f"index_storage_mb: {stats.storage_bytes / 1_000_000:.2f}")
    print(f"index_vector_mb: {stats.vector_bytes / 1_000_000:.2f}")


if __name__ == "__main__":
    main()
