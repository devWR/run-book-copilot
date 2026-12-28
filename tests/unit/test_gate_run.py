import pytest

from adapters.azure.llm_client import CallLimitExceeded, ModelOutputError
from evals.cases import EvalCase
from evals.gate import Answered, RunStopped, run_cases
from evals.gate_judges import JudgeError
from evals.judge import Verdict
from rag.models import CheckedAnswer, Citation


def case(case_id: str = "q1", kind: str = "easy") -> EvalCase:
    answerable = kind != "unanswerable"
    return EvalCase(
        id=case_id,
        question="why 503?",
        type=kind,  # type: ignore[arg-type]
        expected_documents=("runbooks/a.md",) if answerable else (),
        reference_answer="payments" if answerable else "",
        notes="n",
    )


def answered(chunk_ids: tuple[str, ...] = ("runbooks/a.md#0",)) -> Answered:
    checked = CheckedAnswer(
        answerable=True,
        answer="Payments failed.",
        citations=[Citation(chunk_id=chunk_ids[0], quote="q")],
        refusal_reason=None,
    )
    return Answered(checked, list(chunk_ids), ["context text"])


def refused(reason: str = "model_refused") -> Answered:
    checked = CheckedAnswer(answerable=False, answer="", citations=[], refusal_reason=reason)  # type: ignore[arg-type]
    return Answered(checked, ["runbooks/a.md#0"], ["context text"])


class Calls:
    def __init__(self) -> None:
        self.correctness = self.ragas = self.deepeval = 0

    def run(self, cases, answer_fn, ragas=None, deepeval=None, correct=True):
        def correctness_fn(c, text):
            self.correctness += 1
            return Verdict(reason="r", correct=correct)

        def ragas_fn(q, a, ctx):
            self.ragas += 1
            return ragas if ragas is not None else 0.9

        def deepeval_fn(q, a, ctx):
            self.deepeval += 1
            return deepeval if deepeval is not None else 0.8

        return run_cases(cases, answer_fn, correctness_fn, ragas_fn, deepeval_fn)


def test_an_answered_case_is_scored_by_all_three_judges():
    calls = Calls()
    outcomes, errors = calls.run([case()], lambda c: answered())
    [o] = outcomes
    assert (o.answered, o.hit, o.correct) == (True, True, True)
    assert (o.ragas_faithfulness, o.deepeval_faithfulness) == (0.9, 0.8)
    assert errors == []


def test_a_wrong_document_is_a_miss():
    outcomes, _ = Calls().run([case()], lambda c: answered(("runbooks/other.md#0",)))
    assert outcomes[0].hit is False


def test_a_refused_answerable_case_calls_no_judge():
    calls = Calls()
    outcomes, _ = calls.run([case()], lambda c: refused())
    assert outcomes[0].answered is False and outcomes[0].correct is False
    assert (calls.correctness, calls.ragas, calls.deepeval) == (0, 0, 0)


def test_a_correctly_refused_unanswerable_case_is_refused_ok():
    calls = Calls()
    outcomes, _ = calls.run([case("u1", "unanswerable")], lambda c: refused())
    assert (outcomes[0].refused_ok, outcomes[0].hit) == (True, False)
    assert (calls.correctness, calls.ragas, calls.deepeval) == (0, 0, 0)


def test_an_answered_unanswerable_case_is_not_refused_ok_and_not_scored():
    calls = Calls()
    outcomes, _ = calls.run([case("u1", "unanswerable")], lambda c: answered())
    assert outcomes[0].refused_ok is False
    assert (calls.correctness, calls.ragas, calls.deepeval) == (0, 0, 0)


def test_a_judge_error_is_recorded_and_the_next_case_still_runs():
    def ragas(q, a, ctx):
        raise JudgeError("ragas returned no score")

    outcomes, errors = run_cases(
        [case("a"), case("b")],
        lambda c: answered(),
        lambda c, t: Verdict(reason="r", correct=True),
        ragas,
        lambda q, a, ctx: 0.8,
    )
    assert [e.case_id for e in errors] == ["a", "b"]
    assert "no score" in errors[0].message
    assert outcomes == []


def test_a_model_error_is_recorded_not_raised():
    def boom(c):
        raise ModelOutputError("bad")

    outcomes, errors = Calls().run([case()], boom)
    assert outcomes == [] and errors[0].case_id == "q1"


def test_invalid_model_output_is_an_error_not_a_refusal():
    _, errors = Calls().run([case()], lambda c: refused("invalid_model_output"))
    assert errors and "invalid_model_output" in errors[0].message


def test_the_call_limit_stops_the_run_and_keeps_what_was_scored():
    def second_case_hits_the_limit(c):
        if c.id == "b":
            raise CallLimitExceeded("call limit of 1 reached")
        return answered()

    with pytest.raises(RunStopped) as stopped:
        Calls().run([case("a"), case("b"), case("c")], second_case_hits_the_limit)
    assert [o.case_id for o in stopped.value.outcomes] == ["a"]
    assert "call limit" in str(stopped.value)


# --- execute: wiring, exit codes and the run record ---------------------------------------

import json  # noqa: E402
from datetime import UTC, datetime  # noqa: E402

from core.index import IndexStats  # noqa: E402
from core.settings import load_settings  # noqa: E402
from evals.gate import execute  # noqa: E402
from fakes import FakeIndex, FakeLlm  # noqa: E402
from rag.models import ModelAnswer  # noqa: E402

NOW = datetime(2026, 12, 29, 10, 0, 0, tzinfo=UTC)


class _Index(FakeIndex):
    def __init__(self, count: int = 5) -> None:
        super().__init__()
        self.count = count

    def search(self, text, vector, k, mode):
        from core.models import SearchHit

        return [SearchHit("runbooks/a.md#0", "runbooks/a.md", "H", "chunk body", 1.0, "ctx")]

    def stats(self) -> IndexStats:
        return IndexStats(self.count, 0, 0)


def _settings(full_env, tmp_path, ids=("q01", "q09")):
    from pathlib import Path

    s = load_settings(Path("config/settings.toml"), full_env)
    gate = s.gate.model_copy(update={"smoke_case_ids": ids})
    smoke = gate.smoke.model_copy(
        update={
            "hit_rate": 0.0,
            "answered_share": 0.5,
            "ragas_faithfulness": 0.5,
            "deepeval_faithfulness": 0.5,
            "correct_refusal_rate": 0.5,
            "min_answered": 1,
        }
    )
    return s.model_copy(update={"gate": gate.model_copy(update={"smoke": smoke})})


def _good():
    return ModelAnswer(
        answerable=True,
        answer="Payments failed.",
        citations=[{"chunk_id": "runbooks/a.md#0", "quote": "chunk body"}],  # type: ignore[list-item]
    )


def _llm_that_answers():
    good = _good()
    refusal = ModelAnswer(answerable=False, answer="", citations=[])
    return FakeLlm(50, chat=[good, refusal])


def _run(full_env, tmp_path, *, index=None, llm=None, ragas=0.9, deepeval=0.9):
    return execute(
        _settings(full_env, tmp_path),
        full=False,
        prompt_text="PROMPT",
        prompt_source="rag/prompts/answer.md",
        index=index or _Index(),
        answer_llm=llm or _llm_that_answers(),
        correctness=lambda c, t: Verdict(reason="r", correct=True),
        ragas=lambda q, a, ctx: ragas,
        deepeval=lambda q, a, ctx: deepeval,
        out_dir=tmp_path,
        now=NOW,
    )


def test_a_passing_run_exits_0_and_writes_a_record(full_env, tmp_path):
    assert _run(full_env, tmp_path) == 0
    [path] = list(tmp_path.glob("gate-*.json"))
    assert path.name == "gate-20261229T100000Z.json"
    record = json.loads(path.read_text())
    assert record["set"] == "smoke" and record["prompt_text"] == "PROMPT"
    assert record["exit_code"] == 0 and record["errors"] == []
    assert record["scores"]["ragas_faithfulness"] == 0.9
    assert {"chat_deployment", "judge_deployment", "corpus_version"} <= record.keys()


def test_the_record_holds_no_endpoint_or_key(full_env, tmp_path):
    _run(full_env, tmp_path)
    text = next(tmp_path.glob("gate-*.json")).read_text()
    for secret in ("oai.example.com", "search.example.com", "test-key"):
        assert secret not in text


def test_a_score_below_its_threshold_exits_1_and_names_the_metric(full_env, tmp_path, capsys):
    settings = _settings(full_env, tmp_path)
    smoke = settings.gate.smoke.model_copy(update={"ragas_faithfulness": 0.95})
    gate = settings.gate.model_copy(update={"smoke": smoke})
    code = execute(
        settings.model_copy(update={"gate": gate}),
        full=False,
        prompt_text="P",
        prompt_source="x",
        index=_Index(),
        answer_llm=_llm_that_answers(),
        correctness=lambda c, t: Verdict(reason="r", correct=True),
        ragas=lambda q, a, ctx: 0.5,
        deepeval=lambda q, a, ctx: 0.9,
        out_dir=tmp_path,
        now=NOW,
    )
    assert code == 1
    assert "ragas_faithfulness" in capsys.readouterr().out


def test_a_case_error_exits_2_and_prints_no_fail_lines(full_env, tmp_path, capsys):
    llm = FakeLlm(50, chat=[ModelOutputError("bad")] * 4)
    assert _run(full_env, tmp_path, llm=llm) == 2
    out = capsys.readouterr().out
    assert "incomplete run" in out and "FAIL" not in out
    record = json.loads(next(tmp_path.glob("gate-*.json")).read_text())
    assert record["exit_code"] == 2 and record["errors"]


def test_the_call_limit_exits_2_and_the_record_says_where_it_stopped(full_env, tmp_path):
    assert _run(full_env, tmp_path, llm=FakeLlm(1)) == 2
    record = json.loads(next(tmp_path.glob("gate-*.json")).read_text())
    assert "call limit" in record["stopped"]


def test_a_judge_call_limit_stops_the_run_with_the_earlier_cases_kept(full_env, tmp_path):
    calls = iter([0.9])

    def ragas(q, a, ctx):
        try:
            return next(calls)
        except StopIteration:
            raise CallLimitExceeded("call limit of 1 reached") from None

    code = execute(
        _settings(full_env, tmp_path, ids=("q01", "q03")),
        full=False,
        prompt_text="P",
        prompt_source="x",
        index=_Index(),
        answer_llm=FakeLlm(50, chat=[_good(), _good()]),
        correctness=lambda c, t: Verdict(reason="r", correct=True),
        ragas=ragas,
        deepeval=lambda q, a, ctx: 0.9,
        out_dir=tmp_path,
        now=NOW,
    )
    record = json.loads(next(tmp_path.glob("gate-*.json")).read_text())
    assert code == 2 and "call limit" in record["stopped"]
    assert [o["case_id"] for o in record["outcomes"]] == ["q01"]


def test_an_empty_live_index_exits_2_before_any_model_call(full_env, tmp_path):
    llm = _llm_that_answers()
    assert _run(full_env, tmp_path, index=_Index(count=0), llm=llm) == 2
    assert llm.calls == 0


def test_the_gate_never_writes_to_the_index(full_env, tmp_path):
    index = _Index()
    _run(full_env, tmp_path, index=index)
    assert not index.recreated and not index.dropped and not index.chunks


def test_main_exits_2_when_the_prompt_file_is_missing(tmp_path, capsys):
    from evals.gate import main

    assert main(["--prompt-file", str(tmp_path / "missing.md")]) == 2
    assert "prompt file" in capsys.readouterr().out


def test_main_exits_2_when_the_prompt_file_is_empty(tmp_path, capsys):
    from evals.gate import main

    empty = tmp_path / "empty.md"
    empty.write_text("  \n")
    assert main(["--prompt-file", str(empty)]) == 2
