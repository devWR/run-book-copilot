import pytest

from mcp_servers.telemetry.limits import LimitError, Limits


def test_lookback_over_max_is_refused_and_names_the_max():
    with pytest.raises(LimitError, match="60"):
        Limits().lookback(61)


def test_lookback_default_and_bounds():
    assert Limits().lookback(None) == 15
    assert Limits().lookback(60) == 60
    for bad in (0, -5):
        with pytest.raises(LimitError):
            Limits().lookback(bad)


def test_query_over_1000_chars_refused():
    limits = Limits()
    with pytest.raises(LimitError):
        limits.query("a" * 1001)
    assert limits.query("a" * 1000) == "a" * 1000
    with pytest.raises(LimitError):
        limits.query("   ")


def test_clamp_reports_clamping():
    limits = Limits()
    assert limits.clamp(500, 100, 20) == (100, True)
    assert limits.clamp(None, 100, 20) == (20, False)
    with pytest.raises(LimitError):
        limits.clamp(0, 100, 20)


@pytest.mark.parametrize("minutes", [1, 15, 60])
def test_step_keeps_points_under_max(minutes):
    step = Limits().step_seconds(minutes)
    assert step >= 15
    # query_range includes both endpoints, so a window of N seconds yields N // step + 1 points.
    assert minutes * 60 // step + 1 <= 120


def test_from_env_overrides_and_rejects_bad_values():
    assert Limits.from_env({"TELEMETRY_MAX_LOOKBACK_MINUTES": "30"}).max_lookback_minutes == 30
    for bad in ("abc", "0"):
        with pytest.raises(LimitError, match="TELEMETRY_MAX_LOOKBACK_MINUTES"):
            Limits.from_env({"TELEMETRY_MAX_LOOKBACK_MINUTES": bad})


def test_from_env_errors_name_the_variable_but_not_its_value():
    for bad in ("s3cret-value-123", "-s3cret-value-123"):
        with pytest.raises(LimitError) as exc:
            Limits.from_env({"TELEMETRY_MAX_POINTS": bad})
        assert "TELEMETRY_MAX_POINTS" in str(exc.value)
        assert "s3cret-value-123" not in str(exc.value)
    with pytest.raises(LimitError) as exc:
        Limits.from_env({"TELEMETRY_MAX_POINTS": "0"})
    assert "TELEMETRY_MAX_POINTS" in str(exc.value)
