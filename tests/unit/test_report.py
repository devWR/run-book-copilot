import json
from datetime import datetime

from evals.cases import EvalCase
from evals.report import format_details, format_table, write_output
from evals.scoring import CaseResult, SettingKey, SettingResult


def case(id_, type_="easy", heading="H", trap=None):
    answerable = type_ != "unanswerable"
    return EvalCase(
        id=id_,
        question=f"Question {id_} ünï?",
        type=type_,
        expected_documents=("a.md",) if answerable else (),
        reference_answer="Ref." if answerable else "",
        expected_heading=heading if answerable else None,
        trap_document=trap,
        notes="n",
    )


def result(c, hit=True, heading=True, correct=True, refused_ok=None, trap=False, **kw):
    if not c.answerable:
        hit, heading, correct, refused_ok = (
            False,
            None,
            None,
            True if refused_ok is None else refused_ok,
        )
    return CaseResult(
        case=c,
        hit=hit,
        heading_hit=heading if c.expected_heading else None,
        correct=correct,
        refused_ok=refused_ok,
        trap_outranked=trap,
        retrieved_chunk_ids=kw.get("ids", ("a.md#0", "b.md#0")),
        answer=kw.get("answer", "ans"),
        refusal_reason=kw.get("refusal_reason"),
        judge_reason=kw.get("judge_reason", ""),
        error=kw.get("error"),
    )


CURRENT = SettingKey(2000, "hybrid")


def setting(key, results):
    return SettingResult(key=key, cases=results)


def sample():
    a, b, c, u = (
        case("a"),
        case("b"),
        case("c", "ambiguous", trap="t.md"),
        case("u", "unanswerable"),
    )
    s1 = setting(
        SettingKey(300, "vector"),
        [
            result(a),
            result(b, hit=False, heading=False, correct=False, judge_reason="wrong command"),
            result(c, trap=True),
            result(u),
        ],
    )
    s2 = setting(
        CURRENT,
        [
            result(a),
            result(b),
            result(c),
            result(u, refusal_reason="no_valid_citation"),
        ],
    )
    return [s1, s2]


def test_table_shows_counts_percentages_and_marks_current():
    lines = format_table(sample(), CURRENT, retrieval_only=False).splitlines()
    assert lines[0].split() == ["chunk", "mode", "hit@5", "heading@5", "correct", "refused", "ok"]
    first, second = lines[1], lines[2]
    assert "2/3  67%" in first
    assert first.count("2/3  67%") == 3  # hit, heading and correct each miss case b
    assert "1/1 100%" in first
    assert "<- current" not in first
    assert "3/3 100%" in second
    assert second.endswith("<- current")


def test_table_totals_come_from_cases():
    r = setting(CURRENT, [result(case("a"))])
    out = format_table([r], CURRENT, retrieval_only=False)
    assert "1/1 100%" in out
    # no unanswerable cases: refused ok has no total
    assert out.splitlines()[1].count(" -") >= 1


def test_table_marks_errors():
    a = case("a")
    r = setting(CURRENT, [result(a, hit=False, correct=False, error="APIError")])
    assert "errors: 1" in format_table([r], CURRENT, retrieval_only=False)


def test_retrieval_only_leaves_out_answer_columns():
    out = format_table(sample(), CURRENT, retrieval_only=True)
    assert "correct" not in out
    assert "refused" not in out
    assert "hit@5" in out


def test_details_cover_types_failures_traps_refusals_and_errors():
    s = sample()
    s[1].cases.append(result(case("e"), hit=False, correct=False, error="APIError"))
    out = format_details(s, retrieval_only=False)
    assert "easy" in out and "ambiguous" in out
    assert "wrong command" in out
    assert "  trap outranked in c" in out.splitlines()
    assert "no_valid_citation" in out
    assert "APIError" in out


def test_output_file_has_passes_and_failures(tmp_path):
    out_dir = tmp_path / "new" / "dir"
    path = write_output(sample(), out_dir, datetime(2026, 12, 27, 10, 30, 5))
    assert path.parent == out_dir
    assert "20261227" in path.name
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 8
    row = rows[0]
    assert row["setting"] == {"max_chars": 300, "mode": "vector"}
    assert row["case_id"] == "a"
    assert row["type"] == "easy"
    assert row["reference_answer"] == "Ref."
    assert {
        "hit",
        "heading_hit",
        "correct",
        "refused_ok",
        "trap_outranked",
        "answer",
        "refusal_reason",
        "judge_reason",
        "error",
        "question",
    } <= row.keys()
    assert rows[0]["retrieved_chunk_ids"] == ["a.md#0", "b.md#0"]
    assert any(r["correct"] is True for r in rows) and any(r["correct"] is False for r in rows)
    assert "ünï" in path.read_text(encoding="utf-8")


def test_details_list_answered_unanswerable_case_once():
    u = case("u", "unanswerable")
    answered = result(u, refused_ok=False)
    errored = result(case("v", "unanswerable"), refused_ok=False, error="APIError")
    out = format_details([setting(CURRENT, [answered, errored])], retrieval_only=False)
    assert "  failed u: answered an unanswerable question" in out.splitlines()
    assert "failed v" not in out
    assert "error in v: APIError" in out


def test_details_list_retrieval_misses_in_both_modes():
    no_doc = result(case("d"), hit=False, heading=False, correct=False, judge_reason="bad")
    no_heading = result(case("h"), heading=False)
    errored = result(case("e"), hit=False, heading=False, correct=False, error="APIError")
    for retrieval_only in (False, True):
        out = format_details(
            [setting(CURRENT, [no_doc, no_heading, errored])], retrieval_only
        ).splitlines()
        assert "  missed d: no expected document in the top 5" in out
        assert "  missed h: expected heading not in the top 5" in out
        assert not any("missed e" in line for line in out)
    both = format_details([setting(CURRENT, [no_doc])], False)
    assert "failed d: bad" in both and "missed d" in both


def test_retrieval_only_details_leave_out_correct():
    r = setting(CURRENT, [result(case("a"), correct=None)])
    assert "correct" not in format_details([r], retrieval_only=True)
    assert "correct" in format_details([r], retrieval_only=False)
