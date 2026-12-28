from pathlib import Path

import pytest

from core.settings import SettingsError, load_settings
from evals.cases import load_cases

TOML = Path("config/settings.toml")


def _variant(tmp_path: Path, old: str, new: str) -> Path:
    text = TOML.read_text()
    assert old in text
    path = tmp_path / "settings.toml"
    path.write_text(text.replace(old, new))
    return path


def test_repo_settings_load_with_gate_section(full_env):
    g = load_settings(TOML, full_env).gate
    assert len(g.smoke_case_ids) == 15
    assert g.full.min_answered == 15
    assert g.smoke.min_answered == 5
    assert g.ragas_judge_max_calls > 0
    assert g.deepeval_judge_max_calls > 0


def test_smoke_ids_are_real_cases_in_roughly_the_dataset_mix(full_env):
    ids = load_settings(TOML, full_env).gate.smoke_case_ids
    types = {c.id: c.type for c in load_cases()}
    assert set(ids) <= set(types)
    counts = {t: sum(types[i] == t for i in ids) for t in ("easy", "ambiguous", "unanswerable")}
    assert counts == {"easy": 7, "ambiguous": 5, "unanswerable": 3}


def test_duplicate_smoke_ids_are_rejected(tmp_path, full_env):
    bad = _variant(tmp_path, '"q01", "q03"', '"q01", "q01"')
    with pytest.raises(SettingsError, match="unique"):
        load_settings(bad, full_env)


def test_threshold_above_one_is_rejected(tmp_path, full_env):
    text = TOML.read_text().replace("hit_rate = 0.70", "hit_rate = 1.5")
    path = tmp_path / "settings.toml"
    path.write_text(text)
    with pytest.raises(SettingsError, match="hit_rate"):
        load_settings(path, full_env)


def test_refusal_thresholds_allow_exactly_one_miss(full_env):
    g = load_settings(TOML, full_env).gate
    # smoke has 3 unanswerable cases and full has 6: one wrong answer must not fail the gate.
    assert g.smoke.correct_refusal_rate <= 2 / 3
    assert g.full.correct_refusal_rate <= 5 / 6
