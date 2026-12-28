import math
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace


class LimitError(ValueError):
    """The message is shown to the model, so it names the limit and never a URL or key."""


# The truncation note is about 45 characters; a smaller cap could not hold it plus any text.
_MIN_RESULT_CHARS = 200


@dataclass(frozen=True)
class Limits:
    default_lookback_minutes: int = 15
    max_lookback_minutes: int = 60
    max_query_chars: int = 1000
    backend_timeout_s: float = 10.0
    min_step_s: int = 15
    max_points: int = 120
    max_series: int = 20
    sample_points: int = 12
    max_log_lines: int = 100
    default_log_limit: int = 50
    max_log_line_chars: int = 300
    max_traces: int = 10
    default_trace_limit: int = 5
    max_spans: int = 40
    max_result_chars: int = 8000
    excluded_services: tuple[str, ...] = ("otelcol",)

    def validate(self) -> "Limits":
        # Only from_env calls this, so tests can build small Limits directly.
        # Messages name settings only: an env value may be mistyped secret text.
        if self.max_points < 2:
            raise LimitError("TELEMETRY_MAX_POINTS must be at least 2")
        if self.max_result_chars < _MIN_RESULT_CHARS:
            raise LimitError(f"TELEMETRY_MAX_RESULT_CHARS must be at least {_MIN_RESULT_CHARS}")
        pairs = (
            ("default_lookback_minutes", "max_lookback_minutes"),
            ("default_log_limit", "max_log_lines"),
            ("default_trace_limit", "max_traces"),
        )
        for default, ceiling in pairs:
            if getattr(self, default) > getattr(self, ceiling):
                raise LimitError(
                    f"TELEMETRY_{default.upper()} must not exceed TELEMETRY_{ceiling.upper()}"
                )
        return self

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "Limits":
        overrides: dict[str, object] = {}
        for field in fields(cls):
            name = f"TELEMETRY_{field.name.upper()}"
            raw = env.get(name)
            if raw is None:
                continue
            if field.name == "excluded_services":
                overrides[field.name] = tuple(s.strip() for s in raw.split(",") if s.strip())
                continue
            parse = float if field.name == "backend_timeout_s" else int
            try:
                value = parse(raw)
            except ValueError:
                raise LimitError(f"{name} must be a number") from None
            if not math.isfinite(value) or value <= 0:
                raise LimitError(f"{name} must be greater than 0")
            overrides[field.name] = value
        return replace(cls(), **overrides).validate()

    def lookback(self, minutes: int | None) -> int:
        if minutes is None:
            return self.default_lookback_minutes
        if minutes < 1 or minutes > self.max_lookback_minutes:
            raise LimitError(
                f"lookback_minutes must be between 1 and {self.max_lookback_minutes}, got {minutes}"
            )
        return minutes

    def query(self, text: str) -> str:
        stripped = text.strip()
        if not stripped:
            raise LimitError("query must not be empty")
        if len(stripped) > self.max_query_chars:
            raise LimitError(
                f"query is {len(stripped)} characters, the maximum is {self.max_query_chars}"
            )
        return stripped

    def clamp(self, requested: int | None, ceiling: int, default: int) -> tuple[int, bool]:
        if requested is None:
            return min(default, ceiling), False
        if requested < 1:
            raise LimitError(f"value must be at least 1, got {requested}")
        if requested > ceiling:
            return ceiling, True
        return requested, False

    def step_seconds(self, lookback_minutes: int) -> int:
        # query_range includes both endpoints, so N points need only N - 1 intervals.
        needed = math.ceil(lookback_minutes * 60 / (self.max_points - 1))
        return max(self.min_step_s, needed)
