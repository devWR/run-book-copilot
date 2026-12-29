from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


class ShieldError(Exception):
    """The shield gave no usable answer. It holds a type name only, never a URL, key or text."""

    def __init__(self, kind: str) -> None:
        super().__init__(kind)
        self.kind = kind


@dataclass(frozen=True)
class ShieldVerdict:
    question_flagged: bool
    # In the order of the documents that were passed in.
    flagged: tuple[bool, ...]


class Shield(Protocol):
    def check(self, question: str | None, documents: Sequence[str]) -> ShieldVerdict: ...
