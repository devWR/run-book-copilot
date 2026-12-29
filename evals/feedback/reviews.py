"""The decisions of a person about real traces, one JSON line each.

The file is in a public repository, so it never holds the text of a trace.
"""

import json
import unicodedata
from datetime import date
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

from evals.feedback.triage import Problem

REVIEWS = Path("evals/feedback/reviews.jsonl")

Cause = Literal["retrieval", "prompt", "tool", "model"]

# Control, format (also bidirectional) and surrogate characters, line and paragraph separators.
_UNSAFE = frozenset({"Cc", "Cf", "Cs", "Zl", "Zp"})


class Review(BaseModel):
    model_config = ConfigDict(frozen=True)

    trace_id: str
    reviewed_on: date
    source: Literal["chat", "agent"]
    flagged: bool
    random: bool
    judge: Literal["ok", "suspect"] | None
    problem: Problem | None
    good: bool
    cause: Cause | None
    note: str
    case_id: str | None
    not_repeatable: bool
    case_declined: bool = False

    @model_validator(mode="after")
    def _only_a_failure_has_a_cause(self) -> Self:
        if self.good != (self.cause is None):
            raise ValueError("a failure needs a cause, and a good answer has none")
        return self


def load_reviews(path: Path) -> dict[str, Review]:
    return {r.trace_id: r for r in _read(path) if r is not None}


def count_unreadable(path: Path) -> int:
    return sum(r is None for r in _read(path))


def _read(path: Path) -> list[Review | None]:
    """One entry per line that is not blank, None if it cannot be read."""
    if not path.exists():
        return []
    reviews: list[Review | None] = []
    # A write can be cut off in the middle of a character.
    for line in path.read_text(encoding="utf-8", errors="replace").split("\n"):
        if not line.strip():
            continue
        try:
            reviews.append(Review.model_validate_json(line))
        except ValueError:
            # Not only the last line: reviews may have been added after a write that was cut off.
            reviews.append(None)
    return reviews


def append_review(path: Path, review: Review) -> None:
    append_line(path, json_line(review.model_dump(mode="json")))


def escape(text: str) -> str:
    """Shows characters that could rewrite a terminal as JSON escapes. Newlines and tabs stay."""
    return "".join(
        json.dumps(c)[1:-1] if c not in "\n\t" and unicodedata.category(c) in _UNSAFE else c
        for c in text
    )


def json_line(data: dict[str, Any]) -> str:
    # `escape` writes JSON escapes, so the line means the same, and what a person confirms on the
    # screen is exactly what is written.
    return escape(json.dumps(data, ensure_ascii=False))


def append_line(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab+") as f:
        if f.tell() > 0:
            f.seek(-1, 2)
            if f.read(1) != b"\n":
                line = "\n" + line
        f.write(line.encode("utf-8") + b"\n")
