from pathlib import Path

from pydantic import BaseModel

from evals.cases import EvalCase

PROMPT_PATH = Path(__file__).parent / "prompts" / "judge.md"
# Tuning judge.md would silently move the gate and retrieval scores; the agent eval tunes a copy.
AGENT_PROMPT_PATH = Path(__file__).parent / "prompts" / "agent_judge.md"


class Verdict(BaseModel):
    # reason comes first so the model writes its reasoning before it decides
    reason: str
    correct: bool


def load_judge_prompt() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8")


def load_agent_judge_prompt() -> str:
    return AGENT_PROMPT_PATH.read_text(encoding="utf-8")


def judge_text(question: str, kind: str, reference: str, answer: str, llm, prompt: str) -> Verdict:
    user = (
        f"Question: {question}\n"
        f"Type: {kind}\n"
        f"Reference answer: {reference}\n\n"
        f"<answer>\n{answer}\n</answer>"
    )
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": user},
    ]
    return llm.chat_structured(messages, Verdict)


def judge_answer(case: EvalCase, answer: str, llm, prompt: str) -> Verdict:
    return judge_text(case.question, case.type, case.reference_answer, answer, llm, prompt)
