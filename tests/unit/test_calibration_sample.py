import json

import pytest

from evals.calibration.pool import PoolItem, load_pool
from evals.calibration.sample import draw, load_sample, save_sample

FAULTS = ["a", "b", "c", "d", "e"]


def record(fault, case, repeat, *, error=None, refusal=None, answer="the answer"):
    return {
        "case_id": f"{fault}-{case}",
        "fault": fault,
        "repeat": repeat,
        "stop_reason": "answered",
        "answer": answer,
        "citations": [{"chunk_id": "c#1", "quote": "q"}],
        "refusal_reason": refusal,
        "error": error,
        "passed": True,
        "diagnosis_ok": True,
        "judge_reason": "secret verdict",
    }


def write_run(path, records):
    path.write_text(json.dumps({"records": records}), encoding="utf-8")
    return path


def full_pool(tmp_path):
    recs = [record(f, c, r) for f in FAULTS for c in (1, 2, 3) for r in (1, 2, 3, 4)]
    return load_pool([write_run(tmp_path / "agent-1.json", recs)])


def test_pool_skips_errors_and_refusals(tmp_path):
    recs = [
        record("a", 1, 1),
        record("a", 2, 1, error="boom"),
        record("a", 3, 1, refusal="no evidence", answer=""),
    ]
    pool = load_pool([write_run(tmp_path / "agent-1.json", recs)])
    assert [p.case_id for p in pool] == ["a-1"]


def test_draw_is_seeded(tmp_path):
    pool = full_pool(tmp_path)
    ids = lambda s: [i.id for i in s.items]  # noqa: E731
    assert ids(draw(pool, seed=7)) == ids(draw(pool, seed=7))
    assert ids(draw(pool, seed=7)) != ids(draw(pool, seed=8))


def test_draw_sizes_and_faults_do_not_cross_splits(tmp_path):
    sample = draw(full_pool(tmp_path), seed=3)
    tuning = [i for i in sample.items if i.split == "tuning"]
    measurement = [i for i in sample.items if i.split == "measurement"]
    assert (len(tuning), len(measurement)) == (10, 20)
    assert not {i.fault for i in tuning} & {i.fault for i in measurement}
    assert len({i.fault for i in tuning}) == 2
    assert not sample.short


def test_draw_takes_all_when_pool_small(tmp_path):
    recs = [record(f, 1, 1) for f in FAULTS]
    pool = load_pool([write_run(tmp_path / "agent-1.json", recs)])
    sample = draw(pool, seed=1)
    assert len(sample.items) == 5
    assert sample.short


def test_saved_sample_has_no_verdict_fields(tmp_path):
    path = tmp_path / "sample.json"
    save_sample(draw(full_pool(tmp_path), seed=1), path)
    text = path.read_text(encoding="utf-8")
    for leaked in ("passed", "diagnosis_ok", "judge_reason", "secret verdict"):
        assert leaked not in text
    assert load_sample(path).seed == 1


def test_pool_item_keeps_run_name(tmp_path):
    pool = full_pool(tmp_path)
    assert isinstance(pool[0], PoolItem)
    assert pool[0].run == "agent-1"


def test_load_sample_rejects_unknown_split(tmp_path):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"seed": 1, "short": False, "items": [{"split": "x"}]}))
    with pytest.raises(ValueError):
        load_sample(path)


def test_main_writes_sample_and_refuses_to_overwrite(tmp_path):
    from evals.calibration.sample import main

    recs = [record(f, c, r) for f in FAULTS for c in (1, 2, 3) for r in (1, 2, 3, 4)]
    run = write_run(tmp_path / "agent-1.json", recs)
    out = tmp_path / "sample.json"
    argv = ["--runs", str(run), "--seed", "4", "--out", str(out)]
    assert main(argv) == 0
    assert load_sample(out).seed == 4
    # redrawing would change which answers the author has already labeled
    assert main(argv) == 2


def test_pool_skips_baseline_records(tmp_path):
    recs = [record("a", 1, 1), {**record("a", 2, 1), "baseline": True}]
    pool = load_pool([write_run(tmp_path / "agent-1.json", recs)])
    assert [p.case_id for p in pool] == ["a-1"]
