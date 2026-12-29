"""Answers of `/chat` that can be given again without a model call. Lives in one process.

It does not notice a new ingestion: restart the API after one, or wait for the entries to expire.
"""

import re
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence, Set
from dataclasses import dataclass
from math import hypot, sumprod

from rag.models import ChatResult

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
_NEGATIONS = frozenset({"no", "not", "never", "none", "nothing", "without", "cannot"})


def normalise_question(text: str) -> str:
    return " ".join(text.casefold().split())


@dataclass(frozen=True)
class Facts:
    """What must be equal for two questions to share an answer, however close their vectors are."""

    names: frozenset[str]
    numbers: frozenset[tuple[str, int]]
    negated: bool


@dataclass(frozen=True)
class _Entry:
    stored_at: float
    facts: Facts
    vector: Sequence[float]
    result: ChatResult


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    size = hypot(*a) * hypot(*b)
    return sumprod(a, b) / size if size else 0.0


def facts_of(question: str, names: Set[str]) -> Facts:
    text = question.casefold().replace("’", "'")
    words = _WORD.findall(text)
    return Facts(
        names=frozenset(names & {w.removesuffix("'s") for w in words}),
        numbers=frozenset(Counter(_NUMBER.findall(text)).items()),
        negated=any(w in _NEGATIONS or w.endswith("n't") for w in words),
    )


class AnswerCache:
    def __init__(
        self,
        *,
        max_entries: int,
        ttl_s: float,
        threshold: float | None,
        names: Sequence[str],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Without a `threshold` only the same question is found."""
        self._max_entries = max_entries
        self._ttl_s = ttl_s
        self._threshold = threshold
        self._names = frozenset(n.casefold() for n in names)
        self._clock = clock
        # Requests run in threads. A dict keeps its insertion order, so the first is the oldest.
        self._lock = threading.Lock()
        self._entries: dict[str, _Entry] = {}

    def get_exact(self, question: str) -> ChatResult | None:
        with self._lock:
            self._drop_expired()
            entry = self._entries.get(normalise_question(question))
        return None if entry is None else entry.result.model_copy(deep=True)

    def get_similar(
        self, question: str, vector: Sequence[float]
    ) -> tuple[ChatResult, float] | None:
        """The closest stored answer above the threshold, with its similarity."""
        if self._threshold is None:
            return None
        facts = facts_of(question, self._names)
        with self._lock:
            self._drop_expired()
            entries = [e for e in self._entries.values() if e.facts == facts]
        scored = [(cosine(vector, e.vector), e) for e in entries]
        best = max(scored, key=lambda s: s[0], default=None)
        if best is None or best[0] < self._threshold:
            return None
        return best[1].result.model_copy(deep=True), best[0]

    def put(self, question: str, vector: Sequence[float], result: ChatResult) -> None:
        """Keeps only answers. A refusal may be a passing problem, so it is asked again."""
        if not result.answer.answerable:
            return
        key = normalise_question(question)
        entry = _Entry(
            self._clock(), facts_of(question, self._names), vector, result.model_copy(deep=True)
        )
        with self._lock:
            self._drop_expired()
            self._entries.pop(key, None)
            while len(self._entries) >= self._max_entries:
                del self._entries[next(iter(self._entries))]
            self._entries[key] = entry

    def _drop_expired(self) -> None:
        oldest_allowed = self._clock() - self._ttl_s
        for key in [k for k, e in self._entries.items() if e.stored_at <= oldest_allowed]:
            del self._entries[key]
