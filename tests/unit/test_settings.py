from pathlib import Path

import pytest

from core.settings import SettingsError, load_settings

TOML = Path("config/settings.toml")


def _variant(tmp_path: Path, old: str, new: str) -> Path:
    text = TOML.read_text()
    assert old in text
    bad = tmp_path / "settings.toml"
    bad.write_text(text.replace(old, new))
    return bad


def test_loads_toml_and_env(full_env):
    s = load_settings(TOML, full_env)
    assert s.azure_openai.chat_deployment == "gpt-4.1-mini"
    assert s.azure_openai.embedding_dimensions == 1536
    assert s.search.mode == "hybrid" and s.search.top_k == 5
    assert s.azure_openai.endpoint == "https://oai.example.com"
    assert s.azure_openai.api_key.get_secret_value() == "test-key"
    assert s.search.api_key.get_secret_value() == "search-test-key"


def test_missing_env_var_names_the_variable(full_env):
    del full_env["AZURE_SEARCH_API_KEY"]
    with pytest.raises(SettingsError, match="AZURE_SEARCH_API_KEY"):
        load_settings(TOML, full_env)


def test_secret_value_not_in_repr(full_env):
    s = load_settings(TOML, full_env)
    assert "test-key" not in repr(s)


def test_toml_may_not_hold_api_keys(tmp_path, full_env):
    bad = _variant(tmp_path, 'index_name = "runbooks"', 'index_name = "runbooks"\napi_key = "x"')
    with pytest.raises(SettingsError, match="api_key"):
        load_settings(bad, full_env)


def test_overlap_must_be_below_half_of_max(tmp_path, full_env):
    bad = _variant(tmp_path, "max_chars = 2000", "max_chars = 100")
    bad.write_text(bad.read_text().replace("overlap_chars = 200", "overlap_chars = 60"))
    with pytest.raises(SettingsError):
        load_settings(bad, full_env)


def test_unknown_search_mode_rejected(tmp_path, full_env):
    bad = _variant(tmp_path, 'mode = "hybrid"', 'mode = "semantic"')
    with pytest.raises(SettingsError):
        load_settings(bad, full_env)


def test_loads_vector_candidates(full_env):
    assert load_settings(TOML, full_env).search.vector_candidates == 50


def test_vector_candidates_below_top_k_rejected(tmp_path, full_env):
    bad = _variant(tmp_path, "vector_candidates = 50", "vector_candidates = 4")
    with pytest.raises(SettingsError):
        load_settings(bad, full_env)


def test_loads_eval_section(full_env):
    e = load_settings(TOML, full_env).eval
    assert e.judge_deployment == "gpt-4o"
    assert e.index_name == "runbooks-eval"
    assert e.chunk_sizes == (300, 800, 2000)
    assert e.max_calls == 700
    assert e.judge_max_calls == 300


@pytest.mark.parametrize("sizes", ["[300, 300]", "[0]", "[]"])
def test_eval_chunk_sizes_must_be_positive_and_unique(tmp_path, full_env, sizes):
    bad = _variant(tmp_path, "chunk_sizes = [300, 800, 2000]", f"chunk_sizes = {sizes}")
    with pytest.raises(SettingsError):
        load_settings(bad, full_env)


def test_loads_feedback_section(full_env):
    f = load_settings(TOML, full_env).feedback
    assert (f.flagged_max, f.random_size, f.judge_max_calls) == (10, 10, 25)


def test_the_judge_limit_must_cover_both_groups(tmp_path, full_env):
    load_settings(_variant(tmp_path, "judge_max_calls = 25", "judge_max_calls = 20"), full_env)
    bad = _variant(tmp_path, "judge_max_calls = 25", "judge_max_calls = 19")
    with pytest.raises(SettingsError, match="flagged_max \\+ random_size"):
        load_settings(bad, full_env)


def test_reranking_needs_hybrid_search(tmp_path, full_env):
    text = TOML.read_text(encoding="utf-8").replace('mode = "hybrid"', 'mode = "vector"')
    path = tmp_path / "settings.toml"
    path.write_text(text.replace("rerank = false", "rerank = true"), encoding="utf-8")
    with pytest.raises(SettingsError, match="rerank needs"):
        load_settings(path, env=full_env)


def test_chat_may_not_show_more_chunks_than_the_fallback(tmp_path, full_env):
    path = _variant(tmp_path, "top_k = 4\nrerank", "top_k = 6\nrerank")
    with pytest.raises(SettingsError, match=r"chat_search\.top_k"):
        load_settings(path, env=full_env)


def test_the_shipped_cache_finds_identical_questions_only(full_env):
    # A similar question once got the answer to "before a release" for "after a release".
    assert load_settings(env=full_env).answer_cache.similarity_threshold is None


ROUTING_OFF = "[routing]\nenabled = false"


def test_routing_ships_switched_off(full_env):
    routing = load_settings(TOML, full_env).routing
    assert not routing.enabled and routing.deployment is None


def test_routing_on_names_the_cheap_deployment(tmp_path, full_env):
    on = '[routing]\nenabled = true\ncheap_deployment = "small"'
    s = load_settings(_variant(tmp_path, ROUTING_OFF, on), full_env)
    assert s.routing.deployment == "small"


@pytest.mark.parametrize(
    "routing", ["enabled = true", 'enabled = true\ncheap_deployment = "gpt-4.1-mini"']
)
def test_routing_needs_another_deployment(tmp_path, full_env, routing):
    with pytest.raises(SettingsError, match="cheap_deployment"):
        load_settings(_variant(tmp_path, ROUTING_OFF, f"[routing]\n{routing}"), full_env)


def test_routing_needs_room_for_four_calls(tmp_path, full_env):
    on = '[routing]\nenabled = true\ncheap_deployment = "small"'
    path = _variant(tmp_path, ROUTING_OFF, on)
    path.write_text(path.read_text().replace("chat_max_calls = 4", "chat_max_calls = 3"))
    with pytest.raises(SettingsError, match="chat_max_calls"):
        load_settings(path, full_env)


def test_guardrails_section_defaults_when_missing(tmp_path, full_env):
    text = TOML.read_text()
    start = text.index("[guardrails]")
    end = text.index("\n[", start + 1)
    bad = tmp_path / "settings.toml"
    bad.write_text(text[:start] + text[end:])
    s = load_settings(bad, full_env)
    assert not (s.guardrails.question or s.guardrails.runbooks or s.guardrails.telemetry)
    assert s.guardrails.host_suffixes == load_settings(TOML, full_env).guardrails.host_suffixes


def test_guardrails_rejects_unknown_keys(tmp_path, full_env):
    bad = _variant(tmp_path, "[guardrails]", "[guardrails]\nbogus = 1")
    with pytest.raises(SettingsError, match="bogus"):
        load_settings(bad, full_env)


def test_guardrail_switches_are_off_in_the_committed_file(full_env):
    g = load_settings(TOML, full_env).guardrails
    assert (g.question, g.runbooks, g.telemetry, g.rules) == (False, False, False, False)
