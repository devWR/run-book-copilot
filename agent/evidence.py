import re

from rag.citations import check_answer
from rag.models import CheckedAnswer, ModelAnswer

RUNBOOK_TOOL = "search_runbooks"
# The line format is fixed by _format_hit in the runbook_search server.
_CHUNK_START = re.compile(r"^chunk_id: (\S+)$", re.MULTILINE)


class EvidenceStore:
    """What this run actually fetched; a citation is valid only if it points in here."""

    def __init__(self) -> None:
        self._items: dict[str, str] = {}

    def add(self, tool: str, call_index: int, text: str, error: bool) -> str | None:
        if error:
            return None
        if tool == RUNBOOK_TOOL:
            starts = list(_CHUNK_START.finditer(text))
            for i, match in enumerate(starts):
                end = starts[i + 1].start() if i + 1 < len(starts) else len(text)
                self._items[match.group(1)] = text[match.start() : end].strip()
            return None
        key = f"{tool}#{call_index}"
        self._items[key] = text
        return key

    def as_mapping(self) -> dict[str, str]:
        return dict(self._items)


def check_agent_answer(answer: ModelAnswer, store: EvidenceStore) -> CheckedAnswer:
    return check_answer(answer, store.as_mapping())
