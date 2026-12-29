import os
import re
import shutil
import subprocess
import sys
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


def test_telemetry_image_gets_only_the_two_modules_of_core_it_needs() -> None:
    copies = [ln for ln in _text("mcp_servers/telemetry/Dockerfile").splitlines() if "COPY" in ln]
    assert [ln for ln in copies if re.search(r"\bcore\b|COPY \.", ln)] == [
        "COPY core/__init__.py core/redact.py core/tracing.py ./core/"
    ]


def test_the_telemetry_server_starts_with_the_files_of_its_image(tmp_path) -> None:
    """The image leaves most of core out, so one more import there would break it."""
    for line in _text("mcp_servers/telemetry/Dockerfile").splitlines():
        if not line.startswith("COPY ") or "--from" in line or "pyproject" in line:
            continue
        *sources, target = line.split()[1:]
        for source in sources:
            if (ROOT / source).is_dir():
                shutil.copytree(ROOT / source, tmp_path / target)
            else:
                (tmp_path / target).mkdir(parents=True, exist_ok=True)
                shutil.copy(ROOT / source, tmp_path / target)
    code = "import core.redact, mcp_servers.telemetry.__main__ as m; print(m.__file__)"
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": str(tmp_path)}
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    assert str(tmp_path.resolve()) in str(Path(done.stdout.strip()).resolve())
