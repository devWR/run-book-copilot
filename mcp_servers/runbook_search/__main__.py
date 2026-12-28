import os
import sys
from collections.abc import Mapping, Sequence

from adapters.azure.llm_client import LlmClient, build_sdk_client
from adapters.azure.vector_index import AzureVectorIndex
from core.settings import SettingsError, load_settings
from mcp_servers.runbook_search.server import create_server
from mcp_servers.serving import configure_logging, parse_args, run


def main(argv: Sequence[str] | None = None, env: Mapping[str, str] | None = None) -> int:
    configure_logging()
    args = parse_args(argv, prog="python -m mcp_servers.runbook_search")
    env = os.environ if env is None else env
    try:
        settings = load_settings(env=env)
    except SettingsError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    oai = settings.azure_openai
    sdk_client = build_sdk_client(oai)

    # A new client per call keeps the one-call budget per search and holds no state between calls.
    def llm_factory() -> LlmClient:
        return LlmClient(
            sdk_client,
            oai.chat_deployment,
            oai.embedding_deployment,
            oai.embedding_dimensions,
            max_calls=1,
        )

    index = AzureVectorIndex(settings.search, oai.embedding_dimensions)
    run(
        create_server(index, llm_factory, settings.search.mode, settings.search.top_k),
        args,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
