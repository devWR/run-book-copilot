import pytest

from demo_system.run_fault import run


class Recorder:
    def __init__(self):
        self.events = []

    def set_fault(self, service, name):
        self.events.append(("fault", service, name))

    def load(self, profile):
        self.events.append(("load", profile))


def test_starting_a_fault_sets_the_load_then_the_fault_and_prints_the_question(capsys):
    r = Recorder()
    code = run(["3"], stack=r, load=r.load)
    assert code == 0
    assert r.events == [("load", "normal"), ("fault", "orders", "slow_query")]
    assert "Orders requests are timing out" in capsys.readouterr().out


def test_the_pool_fault_runs_under_peak_load():
    r = Recorder()
    run(["5"], stack=r, load=r.load)
    assert r.events[0] == ("load", "peak")


def test_clear_removes_every_fault_and_returns_to_normal_load():
    r = Recorder()
    run(["--clear"], stack=r, load=r.load)
    assert ("fault", "orders", None) in r.events
    assert ("fault", "payments", None) in r.events
    assert r.events[-1] == ("load", "normal")


def test_an_unknown_fault_id_is_an_error():
    r = Recorder()
    with pytest.raises(SystemExit):
        run(["9"], stack=r, load=r.load)
    assert r.events == []
