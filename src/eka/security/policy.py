"""The sanitising policy, read from ``config/security.yaml``."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict

from eka.config import PROFILES_DIR

SECURITY_CONFIG = PROFILES_DIR.parent / "security.yaml"
Kind = Literal["email", "phone", "national_insurance", "date_of_birth", "iban", "card"]
#: Bump when the code behind a rule changes without the configuration changing.
RULES_VERSION = "1"


class RedactionPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kinds: list[Kind]
    company_domains: list[str] = []
    role_mailboxes: list[str] = []


class InjectionPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = True


class SecurityPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    sanitise_on_ingest: bool = True
    sanitise_answers: bool = True
    redact: RedactionPolicy
    injection: InjectionPolicy = InjectionPolicy()

    def fingerprint(self) -> str:
        """Identifies the rules in force. Part of every document's change hash, so a new rule set
        re-indexes everything instead of leaving old text behind."""
        blob = json.dumps(self.model_dump(), sort_keys=True) + RULES_VERSION
        return hashlib.sha256(blob.encode()).hexdigest()[:12]


def load_security_policy(path: Path = SECURITY_CONFIG) -> SecurityPolicy:
    return SecurityPolicy.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
