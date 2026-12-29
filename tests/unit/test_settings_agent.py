from pathlib import Path

import pytest

from core.settings import SettingsError, load_settings

TOML = Path("config/settings.toml")


def _with_servers(tmp_path: Path, servers: str) -> Path:
    text = TOML.read_text()
    head = text.split("[[mcp_servers]]")[0]
    path = tmp_path / "settings.toml"
    path.write_text(head + servers)
    return path


def test_repo_settings_load_with_agent_section(full_env):
    s = load_settings(TOML, full_env)
    assert s.agent.max_model_calls == 8
    assert s.agent.token_budget == 40000
    assert s.agent.max_tool_result_chars == 6000
    assert [m.name for m in s.mcp_servers] == ["runbook_search", "telemetry"]


def test_missing_server_name_is_rejected(tmp_path, full_env):
    path = _with_servers(tmp_path, '[[mcp_servers]]\ntransport = "stdio"\ncommand = "python"\n')
    with pytest.raises(SettingsError, match="name"):
        load_settings(path, full_env)


def test_duplicate_server_names_rejected(tmp_path, full_env):
    one = '[[mcp_servers]]\nname = "a"\ntransport = "stdio"\ncommand = "python"\n'
    with pytest.raises(SettingsError, match="unique"):
        load_settings(_with_servers(tmp_path, one + one), full_env)


def test_unknown_transport_rejected(tmp_path, full_env):
    bad = '[[mcp_servers]]\nname = "a"\ntransport = "websocket"\nurl = "http://x"\n'
    with pytest.raises(SettingsError, match="transport"):
        load_settings(_with_servers(tmp_path, bad), full_env)


def test_stdio_without_command_and_http_without_url_rejected(tmp_path, full_env):
    stdio = '[[mcp_servers]]\nname = "a"\ntransport = "stdio"\n'
    http = '[[mcp_servers]]\nname = "a"\ntransport = "http"\n'
    with pytest.raises(SettingsError, match="command"):
        load_settings(_with_servers(tmp_path, stdio), full_env)
    with pytest.raises(SettingsError, match="url"):
        load_settings(_with_servers(tmp_path, http), full_env)


def test_auth_on_stdio_is_ignored(tmp_path, full_env):
    ok = '[[mcp_servers]]\nname = "a"\ntransport = "stdio"\ncommand = "python"\nauth = "bearer"\n'
    assert load_settings(_with_servers(tmp_path, ok), full_env).mcp_servers[0].name == "a"


def test_max_model_calls_below_two_rejected(tmp_path, full_env):
    text = TOML.read_text().replace("max_model_calls = 8", "max_model_calls = 1")
    path = tmp_path / "settings.toml"
    path.write_text(text)
    with pytest.raises(SettingsError, match="max_model_calls"):
        load_settings(path, full_env)


def test_tool_timeout_is_configured(full_env):
    assert load_settings(TOML, full_env).agent.tool_timeout_s == 30


def test_prefetch_must_leave_two_model_calls(tmp_path, full_env):
    text = TOML.read_text().replace("prefetch = false", "prefetch = true")
    path = tmp_path / "settings.toml"
    path.write_text(text.replace("prefetch_saved_calls = 2", "prefetch_saved_calls = 7"))
    with pytest.raises(SettingsError, match="prefetch_saved_calls"):
        load_settings(path, full_env)
