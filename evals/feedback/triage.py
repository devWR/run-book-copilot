"""Asks the judge whether a trace looks wrong. There is no reference answer to compare with."""

import re
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, model_validator

from evals.feedback.traces import FeedbackTrace

PROMPT_PATH = Path(__file__).parents[1] / "prompts" / "triage_judge.md"

Problem = Literal["unsupported", "contradicted", "incomplete", "wrong_refusal", "off_topic"]

_BLOCK_TAG = re.compile(r"<(?=\s*/?\s*(?:answer|evidence))", re.IGNORECASE)


class TriageVerdict(BaseModel):
    # reason comes first so the model writes its reasoning before it decides
    reason: str
    verdict: Literal["ok", "suspect"]
    problem: Problem | None

    @model_validator(mode="after")
    def _problem_matches_verdict(self) -> Self:
        if (self.verdict == "suspect") != (self.problem is not None):
            raise ValueError("a suspect verdict needs a problem, and an ok verdict has none")
        return self


def load_triage_prompt() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8")


def triage(trace: FeedbackTrace, llm, prompt: str) -> TriageVerdict:
    user = (
        f"Question: {_as_data(trace.question)}\n\n"
        f"<answer>\n{_as_data(trace.answer or '')}\n</answer>\n\n"
        f"<evidence>\n{_as_data(trace.evidence)}\n</evidence>"
    )
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": user},
    ]
    return llm.chat_structured(messages, TriageVerdict)


def _as_data(text: str) -> str:
    # The text comes from users, logs and a model; it must not be able to open or end a block.
    return _BLOCK_TAG.sub("&lt;", text)
