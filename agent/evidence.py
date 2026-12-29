import re
from itertools import pairwise

from rag.citations import check_answer_traced
from rag.models import CheckedAnswer, ModelAnswer

RUNBOOK_TOOL = "search_runbooks"
# The line format is fixed by _format_hit in the runbook_search server.
# A header is the id line followed by the heading_path line; a runbook body that merely contains
# a "chunk_id:" line is not one.
_CHUNK_START = re.compile(r"^chunk_id: (\S+)\nheading_path: ", re.MULTILINE)
_TELEMETRY_KEY = re.compile(r"^[a-z_]+#\d+$")


def split_chunks(text: str) -> tuple[str, list[str]]:
    """The text before the first chunk, and the chunks. Joined they are the input again."""
    starts = [match.start() for match in _CHUNK_START.finditer(text)]
    bounds = [*starts, len(text)]
    return text[: bounds[0]], [text[a:b] for a, b in pairwise(bounds)]


class EvidenceStore:
    """What this run actually fetched; a citation is valid only if it points in here."""

    def __init__(self) -> None:
        self._items: dict[str, str] = {}

    def add(self, tool: str, call_index: int, text: str, error: bool) -> str | None:
        if error:
            return None
        if tool == RUNBOOK_TOOL:
            for chunk in split_chunks(text)[1]:
                match = _CHUNK_START.match(chunk)
                assert match is not None
                chunk_id = match.group(1)
                # First result wins, and runbook text may not take a telemetry key.
                if chunk_id not in self._items and not _TELEMETRY_KEY.match(chunk_id):
                    self._items[chunk_id] = chunk.strip()
            return None
        key = f"{tool}#{call_index}"
        self._items[key] = text
        return key

    def as_mapping(self) -> dict[str, str]:
        return dict(self._items)


def check_agent_answer(answer: ModelAnswer, store: EvidenceStore) -> CheckedAnswer:
    return check_answer_traced(answer, store.as_mapping())
