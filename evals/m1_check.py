"""Milestone 1 check: ask the 10 questions and print answers for the author to judge.

The auto check only covers what code can see (cited documents, refusals). Correctness is judged
by reading. Always exits 0; milestone 2 adds thresholds.
"""

import json
from pathlib import Path
from typing import Any

from rag.models import ChatResult

DATASET = Path(__file__).parent / "datasets" / "m1_questions.jsonl"


def load_cases(path: Path = DATASET) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def auto_check(case: dict[str, Any], result: ChatResult) -> bool:
    answer = result.answer
    if not case["answerable"]:
        return not answer.answerable and not answer.citations
    cited_documents = {c.chunk_id.split("#", 1)[0] for c in answer.citations}
    return answer.answerable and bool(cited_documents & set(case["expected_documents"]))


def main() -> None:
    from adapters.azure.llm_client import LlmClient, build_sdk_client
    from adapters.azure.vector_index import AzureVectorIndex
    from core.settings import load_settings
    from evals.runner import unguarded_note
    from rag.answering import answer_question, load_prompt

    settings = load_settings()
    if note := unguarded_note(settings.guardrails):
        print(f"note: {note}")
    oai = settings.azure_openai
    sdk = build_sdk_client(oai)
    index = AzureVectorIndex(settings.search, oai.embedding_dimensions)
    prompt = load_prompt()

    passed = total_calls = 0
    cases = load_cases()
    for case in cases:
        llm = LlmClient(
            sdk,
            oai.chat_deployment,
            oai.embedding_deployment,
            oai.embedding_dimensions,
            max_calls=settings.limits.chat_max_calls,
            temperature=settings.answer.temperature,
        )
        result = answer_question(
            case["question"], llm, index, settings.search, prompt, settings.chat_search
        )
        total_calls += llm.calls
        ok = auto_check(case, result)
        passed += ok
        a = result.answer
        print(f"=== {case['id']} [{'PASS' if ok else 'FAIL'}] {case['question']}")
        print(f"answerable: {a.answerable}  refusal_reason: {a.refusal_reason}")
        print(f"top_score: {result.top_score}  expected: {case['expected_documents']}")
        print(f"answer: {a.answer}")
        for c in a.citations:
            print(f"  - [{c.chunk_id}] {c.quote}")
        print()
    print(f"auto: {passed}/{len(cases)} passed  llm_calls: {total_calls}")


if __name__ == "__main__":
    main()
