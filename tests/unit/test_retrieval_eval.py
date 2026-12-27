import pytest

from adapters.azure.llm_client import CallLimitExceeded
from core.settings import Settings, SettingsError
from evals import retrieval_eval
from evals.cases import EvalCase
from evals.retrieval_eval import check_config, run
from evals.scoring import CaseResult, SettingKey, SettingResult

CURRENT = SettingKey(2000, "hybrid")


def make_settings(eval_index="runbooks-eval", sizes=(300, 800, 2000), live="runbooks"):
    return Settings.model_validate(
        {
            "azure_openai": {
                "endpoint": "https://o.example.com",
                "api_key": "k",
                "api_version": "v",
                "chat_deployment": "c",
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
            "chunking": {"max_chars": 2000, "overlap_chars": 200},
            "limits": {"chat_max_calls": 3, "ingestion_max_calls": 60},
            "ingestion": {"corpus_dir": "corpus/docs", "embed_batch_size": 16},
            "answer": {"temperature": 0.0},
            "eval": {
                "judge_deployment": "j",
                "index_name": eval_index,
                "chunk_sizes": list(sizes),
                "max_calls": 10,
                "judge_max_calls": 10,
            },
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
        if isinstance(item, Exception):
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


def test_run_other_exception_propagates(tmp_path):
    with pytest.raises(KeyError):
        run(grid(setting(CURRENT), KeyError("x")), CURRENT, False, tmp_path)


def test_module_exposes_main():
    assert callable(retrieval_eval.main)
