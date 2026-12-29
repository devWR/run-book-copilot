import sys

import pytest

from adapters.azure.llm_client import CallLimitExceeded, ModelOutputError
from adapters.azure.vector_index import IndexOperationError
from core.settings import Settings, SettingsError
from evals import retrieval_eval
from evals.cases import EvalCase
from evals.retrieval_eval import check_config, run
from evals.runner import DROP_FAILED_NOTE, IndexChanged, IndexDropFailed
from evals.scoring import CaseResult, SettingKey, SettingResult

CURRENT = SettingKey(2000, "hybrid")


_GATE_THRESHOLDS = {
    "hit_rate": 0.0,
    "answered_share": 0.0,
    "ragas_faithfulness": 0.0,
    "deepeval_faithfulness": 0.0,
    "correct_refusal_rate": 0.0,
    "min_answered": 1,
}


def make_settings(eval_index="runbooks-eval", sizes=(300, 800, 2000), live="runbooks", overlap=200):
    return Settings.model_validate(
        {
            "azure_openai": {
                "endpoint": "https://o.example.com",
                "api_key": "k",
                "api_version": "v",
                "chat_deployment": "answers-model",
                "embedding_deployment": "e",
                "embedding_dimensions": 8,
            },
            "search": {
                "endpoint": "https://s.example.com",
                "api_key": "k",
                "index_name": live,
                "mode": "hybrid",
                "top_k": 5,
                "vector_candidates": 50,
            },
            "chunking": {"max_chars": 2000, "overlap_chars": overlap},
            "limits": {"chat_max_calls": 3, "ingestion_max_calls": 60},
            "ingestion": {"corpus_dir": "corpus/docs", "embed_batch_size": 16},
            "answer": {"temperature": 0.0},
            "agent": {
                "max_model_calls": 8,
                "token_budget": 40000,
                "max_tool_result_chars": 6000,
                "connect_timeout_s": 20,
            },
            "gate": {
                "smoke_case_ids": ["q01"],
                "answer_max_calls": 10,
                "correctness_judge_max_calls": 10,
                "ragas_judge_max_calls": 10,
                "deepeval_judge_max_calls": 10,
                "smoke": _GATE_THRESHOLDS,
                "full": _GATE_THRESHOLDS,
            },
            "eval": {
                "judge_deployment": "judge-model",
                "index_name": eval_index,
                "chunk_sizes": list(sizes),
                "max_calls": 10,
                "judge_max_calls": 10,
            },
            "feedback": {"flagged_max": 10, "random_size": 10, "judge_max_calls": 25},
            "answer_cache": {"enabled": False, "max_entries": 1, "ttl_s": 1, "names": []},
            "chat_search": {"top_k": 5, "rerank": False},
            "routing": {"enabled": False},
            "pricing": {"read_on": "2026-12-29", "models": {}},
        }
    )


def test_check_config_accepts_valid():
    check_config(make_settings())


@pytest.mark.parametrize("eval_index", ["runbooks", "Runbooks"])
def test_check_config_rejects_eval_index_equal_to_live(eval_index):
    with pytest.raises(SettingsError, match="index"):
        check_config(make_settings(eval_index=eval_index))


def test_check_config_rejects_current_size_missing():
    with pytest.raises(SettingsError, match="chunk"):
        check_config(make_settings(sizes=(300, 800)))


def test_check_config_rejects_a_live_overlap_the_grid_does_not_use():
    with pytest.raises(SettingsError, match="overlap"):
        check_config(make_settings(overlap=400))


def setting(key=CURRENT, error=None, correct=True):
    case = EvalCase(
        id="a",
        question="q",
        type="easy",
        expected_documents=("a.md",),
        reference_answer="r",
        expected_heading=None,
        notes="n",
    )
    c = CaseResult(
        case=case,
        hit=True,
        heading_hit=None,
        correct=correct,
        refused_ok=None,
        trap_outranked=False,
        retrieved_chunk_ids=(),
        answer="a",
        refusal_reason=None,
        judge_reason="",
        error=error,
    )
    return SettingResult(key=key, cases=[c])


def grid(*items):
    for item in items:
        if isinstance(item, BaseException):
            raise item
        yield item


def keys():
    return [setting(SettingKey(300, "hybrid")), setting(CURRENT)]


def test_run_success_names_winner(tmp_path, capsys):
    code = run(grid(*keys()), CURRENT, False, tmp_path)
    out = capsys.readouterr().out
    assert code == 0
    assert "winner" in out.lower()
    assert len(list(tmp_path.glob("*.jsonl"))) == 1


def test_run_low_scores_still_return_zero(tmp_path):
    assert run(grid(setting(CURRENT, correct=False)), CURRENT, False, tmp_path) == 0


def test_run_stops_on_call_limit(tmp_path, capsys):
    code = run(grid(setting(CURRENT), CallLimitExceeded("limit")), CURRENT, False, tmp_path)
    out = capsys.readouterr().out
    assert code == 1
    assert "2000" in out
    assert "CallLimitExceeded" in out
    assert "no winner" in out.lower()
    assert "limit of" not in out
    assert len(list(tmp_path.glob("*.jsonl"))) == 1


@pytest.mark.parametrize("error", [IndexOperationError, ModelOutputError, IndexChanged])
def test_run_keeps_finished_results_on_index_and_embedding_errors(tmp_path, capsys, error):
    code = run(
        grid(setting(CURRENT), error("https://secret.example.com")), CURRENT, False, tmp_path
    )
    out = capsys.readouterr().out
    assert code == 1
    assert f"run stopped early: {error.__name__}; no winner" in out
    assert "example.com" not in out
    assert "may still exist" not in out
    assert len(list(tmp_path.glob("*.jsonl"))) == 1


def with_notes(error, *notes):
    for note in notes:
        error.add_note(note)
    return error


DROP_NOTE = f"{DROP_FAILED_NOTE}ServiceRequestError"


@pytest.mark.parametrize("finished", [[], [setting(CURRENT)]])
def test_run_reports_a_failed_drop_after_another_error(tmp_path, capsys, finished):
    error = with_notes(CallLimitExceeded("limit"), DROP_NOTE, "see https://secret.example.com")
    code = run(grid(*finished, error), CURRENT, False, tmp_path)
    out = capsys.readouterr().out
    assert code == 1
    assert "CallLimitExceeded" in out
    assert DROP_NOTE in out
    assert "eval index may still exist" in out
    # Only our own note is safe to print; a library's note could contain an endpoint.
    assert "example.com" not in out


def test_run_says_when_only_the_drop_failed(tmp_path, capsys):
    error = with_notes(IndexDropFailed("https://secret.example.com"), DROP_NOTE)
    code = run(grid(*keys(), error), CURRENT, False, tmp_path)
    out = capsys.readouterr().out
    assert code == 1
    assert "every setting finished; only dropping the eval index failed; no winner" in out
    assert DROP_NOTE in out
    assert "eval index may still exist" in out
    assert "stopped early" not in out
    assert "winner:" not in out
    assert "example.com" not in out
    assert len(list(tmp_path.glob("*.jsonl"))) == 1


def test_run_reports_case_errors_and_a_failed_drop(tmp_path, capsys):
    error = with_notes(IndexDropFailed("x"), DROP_NOTE)
    code = run(grid(setting(CURRENT, error="APIError"), error), CURRENT, False, tmp_path)
    out = capsys.readouterr().out
    assert code == 1
    assert "only dropping" not in out
    assert "some cases have errors" in out
    assert "eval index may still exist" in out


def test_run_with_nothing_finished(tmp_path, capsys):
    code = run(grid(CallLimitExceeded("x")), CURRENT, False, tmp_path)
    assert code == 1
    assert "nothing" in capsys.readouterr().out.lower()
    assert not list(tmp_path.glob("*.jsonl"))


def test_run_errors_mean_no_winner(tmp_path, capsys):
    code = run(grid(setting(CURRENT, error="APIError")), CURRENT, False, tmp_path)
    assert code == 1
    assert "no winner: re-run the grid" in capsys.readouterr().out


def test_run_retrieval_only_names_no_winner(tmp_path, capsys):
    code = run(grid(*keys()), CURRENT, True, tmp_path)
    out = capsys.readouterr().out
    assert code == 0
    assert "retrieval-only" in out.lower()
    assert "winner:" not in out.lower()


@pytest.mark.parametrize("error", [KeyboardInterrupt, KeyError])
def test_run_saves_finished_settings_before_an_unexpected_stop(tmp_path, capsys, error):
    stop = with_notes(error("https://secret.example.com"), DROP_NOTE)
    with pytest.raises(error):
        run(grid(setting(CURRENT), stop), CURRENT, False, tmp_path)
    out = capsys.readouterr().out
    assert "2000" in out
    assert f"run stopped early: {error.__name__}; no winner" in out
    assert "winner:" not in out
    assert "eval index may still exist" in out
    assert "example.com" not in out
    assert len(list(tmp_path.glob("*.jsonl"))) == 1


def test_run_propagates_an_unexpected_stop_when_nothing_finished(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        run(grid(KeyboardInterrupt()), CURRENT, False, tmp_path)
    assert not list(tmp_path.glob("*.jsonl"))


def test_wire_never_points_at_the_live_index():
    wiring = retrieval_eval.wire(make_settings(), retrieval_only=True)
    assert wiring.config.search.index_name == "runbooks-eval"
    assert wiring.index._name == "runbooks-eval"
    assert wiring.config.retrieval_only is True
    assert wiring.current == CURRENT


def test_wire_rejects_an_eval_index_equal_to_the_live_one():
    with pytest.raises(SettingsError, match="index"):
        retrieval_eval.wire(make_settings(eval_index="runbooks"), retrieval_only=False)


def test_wire_gives_each_client_its_own_deployment():
    wiring = retrieval_eval.wire(make_settings(), retrieval_only=False)
    assert wiring.llm._chat_deployment == "answers-model"
    assert wiring.judge_llm._chat_deployment == "judge-model"


@pytest.fixture
def grid_calls(monkeypatch, tmp_path):
    calls = []

    def fake_grid(config, cases, llm, judge_llm, index):
        calls.append((config, llm, judge_llm, index))
        yield from keys()

    monkeypatch.setattr(retrieval_eval, "run_grid", fake_grid)
    monkeypatch.setattr(retrieval_eval, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["retrieval_eval"])
    return calls


def test_main_runs_the_grid_on_the_eval_index(monkeypatch, grid_calls):
    monkeypatch.setattr(retrieval_eval, "load_settings", make_settings)
    with pytest.raises(SystemExit) as info:
        retrieval_eval.main()
    assert info.value.code == 0
    [(config, llm, judge_llm, index)] = grid_calls
    assert config.search.index_name == index._name == "runbooks-eval"
    assert judge_llm._chat_deployment == "judge-model"


def test_main_refuses_to_run_on_the_live_index(monkeypatch, grid_calls):
    monkeypatch.setattr(
        retrieval_eval, "load_settings", lambda: make_settings(eval_index="runbooks")
    )
    with pytest.raises(SettingsError):
        retrieval_eval.main()
    assert grid_calls == []


def _guarded(on):
    from core.settings import GuardrailSettings

    return make_settings().model_copy(update={"guardrails": GuardrailSettings(**on)})


def test_main_says_so_when_a_guard_switch_is_on_because_the_grid_does_not_use_the_guards(
    monkeypatch, grid_calls, capsys
):
    monkeypatch.setattr(retrieval_eval, "load_settings", lambda: _guarded({"rules": True}))
    with pytest.raises(SystemExit):
        retrieval_eval.main()
    assert "this run does not use the guards" in capsys.readouterr().out


def test_main_says_nothing_about_guards_when_every_switch_is_off(monkeypatch, grid_calls, capsys):
    monkeypatch.setattr(retrieval_eval, "load_settings", lambda: _guarded({}))
    with pytest.raises(SystemExit):
        retrieval_eval.main()
    assert "guards" not in capsys.readouterr().out
