"""Which model generates, which judges, and the daily request limits (config/llm.yaml)."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

LLM_CONFIG = Path(__file__).resolve().parents[3] / "config" / "llm.yaml"


class ModelRole(BaseModel):
    model_config = ConfigDict(frozen=True)

    provider: str
    #: Model family or vendor. The judge must differ from the generator (self-preference bias).
    family: str
    model: str
    temperature: float = 0.0
    max_tokens: int = Field(default=512, gt=0)


class LLMConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    generator: ModelRole
    judge: ModelRole
    requests_per_day: dict[str, int]
    #: Optional. Spaces live calls so a long recording stays under a per-minute limit.
    requests_per_minute: dict[str, int] = {}

    def check_judge_separation(self) -> None:
        if self.generator.family == self.judge.family:
            raise ValueError(
                f"the judge must come from a different model family than the generator "
                f"(both are {self.generator.family!r}); change config/llm.yaml"
            )


def load_llm_config(path: Path = LLM_CONFIG) -> LLMConfig:
    cfg = LLMConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    cfg.check_judge_separation()
    return cfg
