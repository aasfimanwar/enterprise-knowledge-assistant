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


def load_profile(settings: Settings) -> ModelProfile:
    """Load the model profile selected by settings."""
    path = settings.profiles_dir / f"{settings.profile}.yaml"
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return ModelProfile.model_validate(data)
