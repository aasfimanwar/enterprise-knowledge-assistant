"""Runtime settings and the LITE/FULL model profiles.

Profiles exist because the dev machine has an 8 GB budget: LITE is the default,
FULL is run on its own with other services stopped. Results for the two profiles
are never mixed (see RESULTS.md).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROFILES_DIR = Path(__file__).resolve().parents[2] / "config" / "profiles"

ProfileName = Literal["lite", "full"]


class ModelProfile(BaseModel):
    """Model choices for one profile. Embedder name and dimension are pinned together."""

    model_config = ConfigDict(frozen=True)

    name: ProfileName
    embedder_model: str
    embedding_dim: int = Field(gt=0)
    reranker_model: str


class Settings(BaseSettings):
    """Environment-driven settings (prefix EKA_)."""

    model_config = SettingsConfigDict(env_prefix="EKA_", env_file=".env", extra="ignore")

    profile: ProfileName = "lite"
    log_level: str = "INFO"
    redis_url: str = "redis://localhost:6379/0"
    profiles_dir: Path = PROFILES_DIR
    gemini_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    pinecone_api_key: SecretStr | None = None
    # Connector secrets (Phase 6). Endpoints and user names live in config/connectors.yaml.
    graph_client_secret: SecretStr | None = None
    s3_access_key: SecretStr | None = None
    s3_secret_key: SecretStr | None = None
    sftp_password: SecretStr | None = None
    smb_password: SecretStr | None = None
    # Authentication (ADR-022). The API only accepts tokens from this issuer.
    oidc_issuer: str | None = None
    oidc_audience: str = "eka-api"
    oidc_jwks_uri: str | None = None
    # A key set stored in a file instead of fetched: for tokens signed offline (ADR-029).
    oidc_jwks_file: Path | None = None
    dev_issuer: bool = False
    dev_issuer_token_ttl_s: int = 900
    # Query service (ADR-021).
    data_dir: Path = Path("data")
    directory_path: Path = Path("corpus/synthetic/principals.json")
    retriever: str = "hybrid"
    rate_limit_per_min: int = 20
    rate_burst: int = 5
    max_concurrent_queries: int = 2
    # The interactive API docs (/docs, /openapi.json): development only.
    api_docs: bool = False
    # Observability (ADR-027). Everything is off unless configured.
    audit_enabled: bool = True
    audit_dir: Path = Path("data/audit")
    metrics_enabled: bool = False
    tracing: Literal["off", "langfuse", "console"] = "off"
    langfuse_host: str = "https://cloud.langfuse.com"
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_project_id: str | None = None
    # Semantic cache (ADR-025). Used only when generation is on.
    cache: Literal["off", "memory", "redis"] = "off"
    cache_ttl_s: int = 3600
    cache_max_entries: int = 200
    cache_threshold_path: Path = Path("evals/cache_threshold.json")
    # Generation (ADR-024). "off" serves retrieval only; "replay" answers from recordings;
    # "record" and "live" call the model within the daily budget.
    generation_mode: Literal["off", "replay", "record", "live"] = "off"
    cassette_path: Path = Path("evals/cassettes/llm.jsonl")
    llm_config_path: Path | None = None
    refusal_threshold_path: Path = Path("evals/refusal_threshold.json")


def load_profile(settings: Settings) -> ModelProfile:
    """Load the model profile selected by settings."""
    path = settings.profiles_dir / f"{settings.profile}.yaml"
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return ModelProfile.model_validate(data)
