import json

import pytest

from demo_system.ground_truth import GroundTruthError, load_faults, parse_faults
from demo_system.orders.app import FAULTS as ORDERS_FAULTS
from demo_system.payments.app import FAULTS as PAYMENTS_FAULTS


def entry(**overrides):
    base = {
        "id": 1,
        "switch": "slow_handler",
        "service": "orders",
        "load_profile": "normal",
        "symptom_question": "why is the frontend slow?",
        "root_cause": {"service": "orders", "cause": "added handler latency"},
        "proving_signals": [{"name": "p95", "kind": "promql", "query": "up"}],
        "distractors": ["slow query"],
    }
    return {**base, **overrides}


def test_the_shipped_file_has_the_five_faults_of_the_readme():
    faults = load_faults()
    assert [f.id for f in faults] == [1, 2, 3, 4, 5]
    assert [f.service for f in faults] == ["orders", "payments", "orders", "payments", "orders"]


def test_every_switch_is_accepted_by_its_service():
    owned = {"orders": ORDERS_FAULTS, "payments": PAYMENTS_FAULTS}
    for fault in load_faults():
        assert fault.switch in owned[fault.service], fault.switch


def test_every_fault_has_a_signal_for_each_query_it_names():
    for fault in load_faults():
        assert fault.proving_signals
        for signal in fault.proving_signals:
            assert signal.kind in {"promql", "logql", "traceql"}
            assert signal.query.strip()


def test_load_profiles_are_known():
    assert {f.load_profile for f in load_faults()} <= {"normal", "peak"}


def test_only_the_pool_fault_needs_peak_load():
    assert [f.id for f in load_faults() if f.load_profile == "peak"] == [5]


def test_parse_returns_typed_entries():
    (fault,) = parse_faults([entry()])
    assert fault.root_cause.service == "orders"
    assert fault.proving_signals[0].kind == "promql"
    assert fault.distractors == ("slow query",)


@pytest.mark.parametrize(
    "bad",
    [
        entry(load_profile="huge"),
        entry(proving_signals=[]),
        entry(proving_signals=[{"name": "x", "kind": "sql", "query": "select 1"}]),
        entry(symptom_question=" "),
        entry(service="nowhere"),
        entry(proving_signals=[{"name": "x", "kind": "promql", "query": None}]),
        entry(distractors=5),
        entry(root_cause="orders"),
        entry(id="one"),
        entry(switch=None),
        entry(
            proving_signals=[
                {"name": "x", "kind": "promql", "query": "up"},
                {"name": "x", "kind": "promql", "query": "up"},
            ]
        ),
        "not a dict",
    ],
)
def test_parse_rejects_a_bad_entry(bad):
    with pytest.raises(GroundTruthError):
        parse_faults([bad])


def test_parse_rejects_duplicate_ids():
    with pytest.raises(GroundTruthError):
        parse_faults([entry(), entry()])


def test_parse_rejects_a_missing_key():
    bad = entry()
    del bad["switch"]
    with pytest.raises(GroundTruthError):
        parse_faults([bad])


def test_the_file_is_plain_json_with_a_faults_list():
    from demo_system.ground_truth import FAULTS_PATH

    assert isinstance(json.loads(FAULTS_PATH.read_text())["faults"], list)


@pytest.mark.parametrize("text", ["{not json", "[]", '{"faults": 3}', '{"other": []}'])
def test_load_rejects_a_broken_file(tmp_path, text):
    path = tmp_path / "faults.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(GroundTruthError):
        load_faults(path)
