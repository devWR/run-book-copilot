import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCKERFILES = ["api/Dockerfile", "ingestion/Dockerfile"]


def _text(path: str) -> str:
    return (ROOT / path).read_text()


@pytest.mark.parametrize("path", DOCKERFILES)
def test_runs_as_non_root(path: str) -> None:
    text = _text(path)
    assert "useradd" in text
    assert text.index("useradd") < text.index("USER app")


@pytest.mark.parametrize("path", DOCKERFILES)
def test_uses_frozen_sync_without_default_groups(path: str) -> None:
    assert "uv sync --frozen --no-install-project --no-default-groups" in _text(path)


@pytest.mark.parametrize("path", DOCKERFILES)
def test_copies_no_secrets_or_unrelated_code(path: str) -> None:
    copies = [line for line in _text(path).splitlines() if line.startswith("COPY")]
    for line in copies:
        assert not re.search(r"\.env|(^|\s)(docs|evals|tests)(/|\s|$)", line), line


def test_ingestion_bakes_corpus() -> None:
    assert "COPY corpus/docs" in _text("ingestion/Dockerfile")


def test_dockerignore_keeps_secrets_and_unrelated_dirs_out() -> None:
    lines = set(_text(".dockerignore").splitlines())
    assert {".env", ".env.*", "**/.env", "**/.env.*", "docs", "evals", "tests"} <= lines


def test_telemetry_image_gets_only_the_tracing_module_from_core() -> None:
    copies = [ln for ln in _text("mcp_servers/telemetry/Dockerfile").splitlines() if "COPY" in ln]
    assert [ln for ln in copies if re.search(r"\bcore\b|COPY \.", ln)] == [
        "COPY core/__init__.py core/tracing.py ./core/"
    ]
