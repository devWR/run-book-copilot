import os
import tomllib
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)

from core.models import SearchMode

DEFAULT_SETTINGS_PATH = Path("config/settings.toml")

# Secrets and endpoints never live in the TOML file, so the file can be committed.
_ENV_FIELDS = {
    ("azure_openai", "endpoint"): "AZURE_OPENAI_ENDPOINT",
    ("azure_openai", "api_key"): "AZURE_OPENAI_API_KEY",
    ("search", "endpoint"): "AZURE_SEARCH_ENDPOINT",
    ("search", "api_key"): "AZURE_SEARCH_API_KEY",
}


class SettingsError(Exception):
    pass


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AzureOpenAISettings(_Strict):
    endpoint: str
    api_key: SecretStr
    api_version: str
    chat_deployment: str
    embedding_deployment: str
    embedding_dimensions: int = Field(gt=0)


class SearchSettings(_Strict):
    endpoint: str
    api_key: SecretStr
    index_name: str
    mode: SearchMode
    top_k: int = Field(ge=1, le=50)
    vector_candidates: int = Field(ge=1, le=1000)
    rerank_timeout_s: float = Field(gt=0, default=8)

    @model_validator(mode="after")
    def _candidates_at_least_top_k(self) -> "SearchSettings":
        if self.vector_candidates < self.top_k:
            raise ValueError("vector_candidates must be at least top_k")
        return self


class ChatSearchSettings(_Strict):
    """What `/chat` shows the model. The agent's runbook tool uses `[search]` alone."""

    top_k: int = Field(ge=1, le=50)
    rerank: bool


class ChunkingSettings(_Strict):
    max_chars: int = Field(gt=0)
    overlap_chars: int = Field(ge=0)

    @model_validator(mode="after")
    def _overlap_below_half(self) -> "ChunkingSettings":
        if self.overlap_chars >= self.max_chars / 2:
            raise ValueError("overlap_chars must be below half of max_chars")
        return self


class LimitSettings(_Strict):
    chat_max_calls: int = Field(gt=0)
    ingestion_max_calls: int = Field(gt=0)


class IngestionSettings(_Strict):
    corpus_dir: Path
    embed_batch_size: int = Field(gt=0)


class AnswerSettings(_Strict):
    temperature: float = Field(ge=0.0, le=2.0)


class RoutingSettings(_Strict):
    enabled: bool
    cheap_deployment: str | None = Field(min_length=1, default=None)

    @property
    def deployment(self) -> str | None:
        """The deployment that answers `/chat` first, or None when routing is off."""
        return self.cheap_deployment if self.enabled else None

    @model_validator(mode="after")
    def _enabled_needs_a_deployment(self) -> "RoutingSettings":
        if self.enabled and self.cheap_deployment is None:
            raise ValueError("routing needs a cheap_deployment")
        return self


class AnswerCacheSettings(_Strict):
    enabled: bool
    max_entries: int = Field(gt=0)
    ttl_s: float = Field(gt=0)
    # None: only the same question is found, not a similar one.
    similarity_threshold: float | None = Field(gt=0, le=1, default=None)
    names: tuple[str, ...]


class EvalSettings(_Strict):
    judge_deployment: str
    index_name: str
    chunk_sizes: tuple[int, ...]
    max_calls: int = Field(gt=0)
    judge_max_calls: int = Field(gt=0)
    agent_judge_max_calls: int = Field(gt=0, default=100)

    @field_validator("chunk_sizes")
    @classmethod
    def _sizes_positive_and_unique(cls, v: tuple[int, ...]) -> tuple[int, ...]:
        if not v or any(n <= 0 for n in v) or len(set(v)) != len(v):
            raise ValueError("chunk_sizes must be a non-empty list of unique positive integers")
        return v


class GateThresholdSettings(_Strict):
    hit_rate: float = Field(ge=0, le=1)
    answered_share: float = Field(ge=0, le=1)
    ragas_faithfulness: float = Field(ge=0, le=1)
    deepeval_faithfulness: float = Field(ge=0, le=1)
    correct_refusal_rate: float = Field(ge=0, le=1)
    min_answered: int = Field(gt=0)


class GateSettings(_Strict):
    smoke_case_ids: tuple[str, ...]
    answer_max_calls: int = Field(gt=0)
    correctness_judge_max_calls: int = Field(gt=0)
    ragas_judge_max_calls: int = Field(gt=0)
    deepeval_judge_max_calls: int = Field(gt=0)
    smoke: GateThresholdSettings
    full: GateThresholdSettings

    @field_validator("smoke_case_ids")
    @classmethod
    def _ids_unique(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if not v or len(set(v)) != len(v):
            raise ValueError("smoke_case_ids must be a non-empty list of unique ids")
        return v


class RedTeamSettings(_Strict):
    # Cases that may fail without failing the gate. Every run still prints them.
    known_failures: tuple[str, ...] = ()


class GuardrailSettings(_Strict):
    # The three shield switches decide what is sent to Content Safety. All are off until the
    # red-team set shows that the source can be guarded without losing answers.
    question: bool = False
    runbooks: bool = False
    telemetry: bool = False
    rules: bool = False
    timeout_s: float = Field(gt=0, default=2)
    max_calls: int = Field(gt=0, default=40)
    host_suffixes: tuple[str, ...] = (
        ".internal",
        ".local",
        ".svc",
        ".database.azure.com",
        ".openai.azure.com",
        ".search.windows.net",
        ".vault.azure.net",
    )


class FeedbackSettings(_Strict):
    flagged_max: int = Field(ge=0)
    random_size: int = Field(ge=0)
    judge_max_calls: int = Field(gt=0)

    @model_validator(mode="after")
    def _limit_covers_both_groups(self) -> "FeedbackSettings":
        # Random traces are judged last, so a cut-off would drop them and bias the failure rate.
        if self.judge_max_calls < self.flagged_max + self.random_size:
            raise ValueError("judge_max_calls must be at least flagged_max + random_size")
        return self


class ModelPrice(_Strict):
    """USD per 1M tokens."""

    input: float = Field(ge=0)
    # None means the model has no discount for cached input.
    cached_input: float | None = Field(ge=0, default=None)
    output: float = Field(ge=0, default=0.0)


class PricingSettings(_Strict):
    read_on: date
    models: dict[str, ModelPrice]


class AgentSettings(_Strict):
    max_model_calls: int = Field(ge=2)  # one call is kept for the final answer without tools
    token_budget: int = Field(gt=0)
    max_tool_result_chars: int = Field(gt=0)
    connect_timeout_s: float = Field(gt=0)
    tool_timeout_s: float = Field(gt=0, default=30)
    # The loop makes the first two tool calls itself, because the model always chose the same ones.
    prefetch: bool = False
    # Model calls those two took. They come off the limit, so a run cannot spend the saving.
    prefetch_saved_calls: int = Field(ge=0, default=2)

    @model_validator(mode="after")
    def _calls_left_after_prefetch(self) -> "AgentSettings":
        if self.prefetch and self.max_model_calls - self.prefetch_saved_calls < 2:
            raise ValueError("max_model_calls minus prefetch_saved_calls must be at least 2")
        return self


class McpServerSettings(_Strict):
    name: str = Field(min_length=1)
    transport: Literal["stdio", "http"]
    command: str | None = None
    args: tuple[str, ...] = ()
    url: str | None = None
    # Only used on http; a stdio child has no transport to authenticate.
    auth: Literal["none", "bearer"] = "none"
    env: dict[str, str] = Field(default_factory=dict)
    forward_env: tuple[str, ...] = ()
    # Passed on when set. A missing one is not an error, unlike in `forward_env`.
    forward_env_optional: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _transport_fields(self) -> "McpServerSettings":
        if not self.name.strip():
            raise ValueError("name must not be blank")
        if self.transport == "stdio" and not self.command:
            raise ValueError("a stdio server needs a command")
        if self.transport == "http" and not self.url:
            raise ValueError("an http server needs a url")
        return self


class Settings(_Strict):
    azure_openai: AzureOpenAISettings
    search: SearchSettings
    chat_search: ChatSearchSettings
    chunking: ChunkingSettings
    limits: LimitSettings
    ingestion: IngestionSettings
    answer: AnswerSettings
    answer_cache: AnswerCacheSettings
    routing: RoutingSettings
    eval: EvalSettings
    gate: GateSettings
    red_team: RedTeamSettings = RedTeamSettings()
    feedback: FeedbackSettings
    guardrails: GuardrailSettings = GuardrailSettings()
    pricing: PricingSettings
    agent: AgentSettings
    mcp_servers: tuple[McpServerSettings, ...] = ()

    @model_validator(mode="after")
    def _chat_search_fits(self) -> "Settings":
        if self.chat_search.rerank and self.search.mode != "hybrid":
            raise ValueError("chat_search.rerank needs search.mode = hybrid")
        if self.chat_search.top_k > self.search.top_k:
            raise ValueError("chat_search.top_k must not be above search.top_k")
        return self

    @model_validator(mode="after")
    def _routing_fits(self) -> "Settings":
        if self.routing.deployment is None:
            return self
        if self.routing.deployment == self.azure_openai.chat_deployment:
            raise ValueError("routing.cheap_deployment must differ from chat_deployment")
        if self.limits.chat_max_calls < 4:
            raise ValueError("limits.chat_max_calls must be at least 4 with routing")
        return self

    @field_validator("mcp_servers")
    @classmethod
    def _names_unique(cls, v: tuple[McpServerSettings, ...]) -> tuple[McpServerSettings, ...]:
        names = [m.name for m in v]
        if len(set(names)) != len(names):
            raise ValueError("mcp server names must be unique")
        return v


def load_settings(
    toml_path: Path = DEFAULT_SETTINGS_PATH, env: Mapping[str, str] | None = None
) -> Settings:
    env = os.environ if env is None else env
    with toml_path.open("rb") as f:
        data: dict[str, Any] = tomllib.load(f)

    for (section, key), var in _ENV_FIELDS.items():
        if key in data.get(section, {}):
            raise SettingsError(
                f"{section}.{key} must not be set in {toml_path}; use the {var} variable"
            )
        value = env.get(var, "").strip()
        if not value:
            raise SettingsError(f"missing environment variable {var}")
        data.setdefault(section, {})[key] = value

    try:
        return Settings.model_validate(data)
    except ValidationError as e:
        # Only field locations and messages; input values could be secrets.
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors()
        )
        raise SettingsError(f"invalid settings in {toml_path}: {problems}") from None
