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


def test_max_points_of_one_is_refused_because_the_step_divides_by_it():
    with pytest.raises(LimitError, match="TELEMETRY_MAX_POINTS"):
        Limits.from_env({"TELEMETRY_MAX_POINTS": "1"})
    assert Limits.from_env({"TELEMETRY_MAX_POINTS": "2"}).step_seconds(15) > 0


def test_max_result_chars_has_a_floor_so_truncation_cannot_overshoot():
    from mcp_servers.telemetry.summarise import truncate_result

    with pytest.raises(LimitError, match="TELEMETRY_MAX_RESULT_CHARS"):
        Limits.from_env({"TELEMETRY_MAX_RESULT_CHARS": "10"})
    floor = Limits.from_env({"TELEMETRY_MAX_RESULT_CHARS": "200"}).max_result_chars
    assert len(truncate_result("x" * 10_000_000, floor)) <= floor


@pytest.mark.parametrize(
    "env,name",
    [
        ({"TELEMETRY_MAX_LOOKBACK_MINUTES": "5"}, "TELEMETRY_DEFAULT_LOOKBACK_MINUTES"),
        ({"TELEMETRY_MAX_LOG_LINES": "10"}, "TELEMETRY_DEFAULT_LOG_LIMIT"),
        ({"TELEMETRY_MAX_TRACES": "2"}, "TELEMETRY_DEFAULT_TRACE_LIMIT"),
    ],
)
def test_a_default_above_its_ceiling_is_refused(env, name):
    with pytest.raises(LimitError, match=name):
        Limits.from_env(env)


def test_cross_field_errors_do_not_echo_values():
    with pytest.raises(LimitError) as exc:
        Limits.from_env({"TELEMETRY_MAX_LOOKBACK_MINUTES": "5"})
    assert "5" not in str(exc.value).replace("TELEMETRY_MAX_LOOKBACK_MINUTES", "")


def test_default_result_limits_are_configurable():
    limits = Limits.from_env(
        {"TELEMETRY_DEFAULT_LOG_LIMIT": "7", "TELEMETRY_DEFAULT_TRACE_LIMIT": "3"}
    )
    assert (limits.default_log_limit, limits.default_trace_limit) == (7, 3)
