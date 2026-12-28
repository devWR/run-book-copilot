from evals.agent_cases import AgentCase
from evals.calibration.label import (
    Label,
    append_label,
    load_labels,
    main,
    order,
    render,
)
from evals.calibration.sample import Sample, SampleItem, save_sample


def item(n, split="tuning"):
    return SampleItem(
        run="agent-1",
        case_id=f"f-{n}",
        fault="f",
        repeat=1,
        stop_reason="answered",
        answer=f"answer {n}",
        citations=[{"chunk_id": "c#1", "quote": f"quote {n}"}],
        split=split,
    )


def case(n):
    return AgentCase(
        id=f"f-{n}",
        fault="f",
        question=f"question {n}",
        expect_tools=("search_runbooks",),
        expect_diagnosis=f"diagnosis {n}",
        expect_evidence=("x",),
    )


def make_sample(n=4):
    return Sample(
        seed=5,
        short=False,
        items=[item(i, "tuning" if i % 2 else "measurement") for i in range(n)],
    )


def test_render_hides_split_and_verdict():
    text = render(item(1), case(1))
    for shown in ("question 1", "diagnosis 1", "answer 1", "quote 1", "answered"):
        assert shown in text
    for hidden in ("tuning", "measurement", "passed", "verdict"):
        assert hidden not in text


def test_order_is_stable_per_seed_and_complete():
    sample = make_sample(8)
    assert [i.id for i in order(sample)] == [i.id for i in order(sample)]
    assert sorted(i.id for i in order(sample)) == sorted(i.id for i in sample.items)
    assert [i.id for i in order(sample)] != [i.id for i in sample.items]


def test_load_labels_ignores_torn_last_line(tmp_path):
    path = tmp_path / "labels.jsonl"
    append_label(path, Label(id="a", correct=True, borderline=False, note=""))
    with path.open("a", encoding="utf-8") as f:
        f.write('{"id": "b", "corr')
    assert list(load_labels(path)) == ["a"]


def test_main_saves_each_label_and_resumes(tmp_path):
    sample_path, labels_path = tmp_path / "s.json", tmp_path / "labels.jsonl"
    save_sample(make_sample(3), sample_path)
    cases = {f"f-{i}": case(i) for i in range(3)}
    argv = ["--sample", str(sample_path), "--labels", str(labels_path)]

    # first sitting: label one answer, then quit
    answers = iter(["y", "n", "", "q"])
    main(argv, cases=cases, input_fn=lambda _: next(answers))
    first = load_labels(labels_path)
    assert len(first) == 1
    done = next(iter(first.values()))
    assert (done.correct, done.borderline, done.note) == (True, False, "")

    # second sitting: only the two unlabeled answers are shown
    shown = []
    answers = iter(["n", "y", "unsure", "y", "n", ""])
    main(argv, cases=cases, input_fn=lambda p: shown.append(p) or next(answers))
    assert len(load_labels(labels_path)) == 3
    assert sum("correct" in p for p in shown) == 2
