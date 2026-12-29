import json

import pytest

from evals.run_files import write_json


def test_the_file_is_indented_json_with_a_final_newline(tmp_path):
    path = tmp_path / "runs" / "gate.json"
    write_json(path, {"b": 1, "a": ["zażółć"]})
    expected = json.dumps({"b": 1, "a": ["zażółć"]}, indent=2) + "\n"
    assert path.read_text(encoding="utf-8") == expected


@pytest.mark.parametrize("error", [OSError, KeyboardInterrupt])
def test_a_failed_second_write_keeps_the_first_file_and_leaves_no_other(
    tmp_path, monkeypatch, error
):
    path = tmp_path / "gate.json"
    write_json(path, {"complete": False})

    def broken(source, target):
        raise error

    monkeypatch.setattr("os.replace", broken)
    with pytest.raises(error):
        write_json(path, {"complete": True})
    assert json.loads(path.read_text()) == {"complete": False}
    assert list(tmp_path.iterdir()) == [path]
