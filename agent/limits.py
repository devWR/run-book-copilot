import hashlib
import json
from collections.abc import Mapping
from typing import Any, Literal

from core.settings import AgentSettings


def _key(tool: str, arguments: Mapping[str, Any]) -> str:
    return tool + json.dumps(arguments, sort_keys=True, default=str)


def args_hash(tool: str, arguments: Mapping[str, Any]) -> str:
    return hashlib.sha256(_key(tool, arguments).encode()).hexdigest()[:8]


class RunGuard:
    """The four limits of one run as plain counters; nothing here depends on the prompt."""

    def __init__(self, settings: AgentSettings) -> None:
        self._s = settings
        self._max_calls = settings.max_model_calls
        self._calls = 0
        self._tokens = 0
        self._seen: set[str] = set()
        self._repeats = 0

    @property
    def calls(self) -> int:
        return self._calls

    @property
    def tokens(self) -> int:
        return self._tokens

    def lower_call_limit(self, by: int) -> None:
        self._max_calls -= by

    def can_call_with_tools(self) -> bool:
        # The last call is kept for the final answer without tools.
        return self._calls < self._max_calls - 1

    def record_call(self, total_tokens: int) -> None:
        self._calls += 1
        self._tokens += total_tokens

    def over_budget(self) -> bool:
        return self._tokens > self._s.token_budget

    def check_repeat(
        self, tool: str, arguments: Mapping[str, Any]
    ) -> Literal["new", "skip", "stop"]:
        key = _key(tool, arguments)
        if key not in self._seen:
            self._seen.add(key)
            return "new"
        self._repeats += 1
        return "skip" if self._repeats == 1 else "stop"

    def forget(self, tool: str, arguments: Mapping[str, Any]) -> None:
        # A failed call may be a timeout or a backend blip, so the same call is allowed again.
        self._seen.discard(_key(tool, arguments))

    def cap(self, text: str) -> str:
        limit = self._s.max_tool_result_chars
        if len(text) <= limit:
            return text
        # The note's length depends on the digits it prints, so size it for the worst case.
        note_room = len(f"\n[cut: {len(text)} characters left out]")
        kept = text[: limit - note_room]
        return f"{kept}\n[cut: {len(text) - len(kept)} characters left out]"
