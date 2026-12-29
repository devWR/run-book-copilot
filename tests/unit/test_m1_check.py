import pytest

from evals.m1_check import auto_check, load_cases
from rag.models import ChatResult, CheckedAnswer, Citation


def _result(answerable: bool, cited: list[str]) -> ChatResult:
    return ChatResult(
        answer=CheckedAnswer(
            answerable=answerable,
            answer="x",
            citations=[Citation(chunk_id=c, quote="q") for c in cited],
            refusal_reason=None if answerable else "model_refused",
        ),
        retrieved_chunk_ids=cited,
        top_score=0.1,
    )


ANSWERABLE = {"answerable": True, "expected_documents": ["runbooks/a.md", "services/b.md"]}
UNANSWERABLE = {"answerable": False, "expected_documents": []}


def test_answerable_passes_when_a_cited_document_is_expected():
    assert auto_check(ANSWERABLE, _result(True, ["services/b.md#2#aaaaaaaaaaaa"]))


def test_answerable_fails_when_cited_documents_are_unexpected():
    assert not auto_check(ANSWERABLE, _result(True, ["public/x.md#0#aaaaaaaaaaaa"]))


def test_answerable_fails_when_refused():
    assert not auto_check(ANSWERABLE, _result(False, []))


def test_unanswerable_passes_only_when_refused_without_citations():
    assert auto_check(UNANSWERABLE, _result(False, []))
    assert not auto_check(UNANSWERABLE, _result(True, ["runbooks/a.md#0#aaaaaaaaaaaa"]))


def test_dataset_has_ten_cases_with_eight_answerable():
    cases = load_cases()
    assert len(cases) == 10 and sum(c["answerable"] for c in cases) == 8


@pytest.mark.parametrize(("on", "said"), [({"runbooks": True}, True), ({}, False)])
def test_main_says_when_a_guard_switch_is_on_that_it_does_not_use_the_guards(
    full_env, monkeypatch, capsys, on, said
):
    from pathlib import Path

    from core.settings import GuardrailSettings, load_settings
    from evals import m1_check

    settings = load_settings(Path("config/settings.toml"), full_env)
    settings = settings.model_copy(update={"guardrails": GuardrailSettings(**on)})
    monkeypatch.setattr("core.settings.load_settings", lambda: settings)
    monkeypatch.setattr("adapters.azure.llm_client.build_sdk_client", lambda *a: object())
    monkeypatch.setattr("adapters.azure.vector_index.AzureVectorIndex", lambda *a: object())
    monkeypatch.setattr(m1_check, "load_cases", lambda: [])
    m1_check.main()
    assert ("this run does not use the guards" in capsys.readouterr().out) is said
