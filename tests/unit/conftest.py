import pytest


@pytest.fixture
def full_env() -> dict[str, str]:
    return {
        "AZURE_OPENAI_ENDPOINT": "https://oai.example.com",
        "AZURE_OPENAI_API_KEY": "test-key",
        "AZURE_SEARCH_ENDPOINT": "https://search.example.com",
        "AZURE_SEARCH_API_KEY": "search-test-key",
    }
