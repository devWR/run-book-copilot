import os
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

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

    @model_validator(mode="after")
    def _candidates_at_least_top_k(self) -> "SearchSettings":
        if self.vector_candidates < self.top_k:
            raise ValueError("vector_candidates must be at least top_k")
        return self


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


class EvalSettings(_Strict):
    judge_deployment: str
    index_name: str
    chunk_sizes: tuple[int, ...]
    max_calls: int = Field(gt=0)
    judge_max_calls: int = Field(gt=0)

    @field_validator("chunk_sizes")
    @classmethod
    def _sizes_positive_and_unique(cls, v: tuple[int, ...]) -> tuple[int, ...]:
        if not v or any(n <= 0 for n in v) or len(set(v)) != len(v):
            raise ValueError("chunk_sizes must be a non-empty list of unique positive integers")
        return v


class Settings(_Strict):
    azure_openai: AzureOpenAISettings
    search: SearchSettings
    chunking: ChunkingSettings
    limits: LimitSettings
    ingestion: IngestionSettings
    answer: AnswerSettings
    eval: EvalSettings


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
