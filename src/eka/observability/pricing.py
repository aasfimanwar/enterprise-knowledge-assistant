"""What a model call would cost at list price, even while it runs on a free tier.

This is a "shadow" price: it shows what the usage would cost on a paid plan. It is an estimate
from ``config/pricing.yaml`` and must be rechecked against the provider before anyone relies on it.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from eka.config import PROFILES_DIR

PRICING_CONFIG = PROFILES_DIR.parent / "pricing.yaml"


class ModelPrice(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    input_per_mtok: float
    output_per_mtok: float
    note: str = ""


class Pricing(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    checked: str
    currency: str = "USD"
    models: dict[str, ModelPrice]

    def cost(self, model: str, input_tokens: int | None, output_tokens: int | None) -> float | None:
        """None when the model is not priced or the token counts are unknown."""
        price = self.models.get(model)
        if price is None or input_tokens is None or output_tokens is None:
            return None
        return (
            input_tokens * price.input_per_mtok + output_tokens * price.output_per_mtok
        ) / 1_000_000


def load_pricing(path: Path = PRICING_CONFIG) -> Pricing:
    return Pricing.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
