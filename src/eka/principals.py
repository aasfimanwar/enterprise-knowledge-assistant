"""Users, groups and the principal sets used for access filtering."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from eka.documents import PUBLIC_PRINCIPAL


class UserRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str
    display_name: str
    role: str
    groups: tuple[str, ...]


class Directory(BaseModel):
    """A tiny stand-in for an identity provider. Phase 4 maps real Entra-style claims instead."""

    users: dict[str, UserRecord]

    def get(self, user_id: str) -> UserRecord:
        try:
            return self.users[user_id]
        except KeyError as exc:
            known = ", ".join(sorted(self.users))
            raise KeyError(f"unknown user {user_id!r}; known users: {known}") from exc


def principals_for(user: UserRecord) -> frozenset[str]:
    """Everything a user may match in a document ACL, including the public principal."""
    return frozenset(
        {PUBLIC_PRINCIPAL, f"user:{user.user_id}", *(f"group:{g}" for g in user.groups)}
    )


def acl_allows(acl: tuple[str, ...] | list[str], principals: frozenset[str]) -> bool:
    """True if the document ACL intersects the caller's principals."""
    return bool(principals.intersection(acl))


def load_directory(path: Path) -> Directory:
    data = json.loads(path.read_text(encoding="utf-8"))
    return Directory.model_validate(data)
