"""Guardrails that keep docker-compose inside the 8 GB machine budget.

Docker/WSL2 is capped at about 3 GB (see docs/windows-setup.md). These tests fail if a
service lacks a memory cap or a profile, binds to a public interface, or if any
combination of profiles that is meant to run together exceeds the budget.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

COMPOSE = Path(__file__).resolve().parents[2] / "docker-compose.yml"
WSL_BUDGET_MIB = 2560
# Profiles that may run alongside "core" or "tools". Connector profiles are never combined with
# each other (one connector at a time).
CONNECTORS = ["connector-sharepoint", "connector-sftp", "connector-smb", "connector-s3"]
ALONGSIDE_CORE = CONNECTORS


def _services() -> dict[str, dict[str, Any]]:
    data = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
    services: dict[str, dict[str, Any]] = data["services"]
    return services


def _mib(value: str) -> int:
    match = re.fullmatch(r"(\d+)([mg])", value.strip().lower())
    assert match, f"unsupported mem_limit format: {value!r}"
    amount, unit = int(match.group(1)), match.group(2)
    return amount * (1024 if unit == "g" else 1)


def test_every_service_has_a_profile_and_memory_cap() -> None:
    for name, svc in _services().items():
        assert svc.get("profiles"), f"{name} has no profile"
        assert "mem_limit" in svc, f"{name} has no mem_limit"


def test_published_ports_bind_to_localhost_only() -> None:
    for name, svc in _services().items():
        for port in svc.get("ports", []):
            assert str(port).startswith("127.0.0.1:"), f"{name} publishes {port} publicly"


def _total_for(profiles: set[str]) -> int:
    return sum(
        _mib(svc["mem_limit"])
        for svc in _services().values()
        if profiles & set(svc.get("profiles", []))
    )


def test_core_profile_fits_the_wsl_budget() -> None:
    assert _total_for({"core"}) <= WSL_BUDGET_MIB


@pytest.mark.parametrize("connector", ALONGSIDE_CORE)
def test_core_plus_one_connector_fits_the_wsl_budget(connector: str) -> None:
    assert _total_for({"core", connector}) <= WSL_BUDGET_MIB


def test_tools_profile_runs_alone_within_the_wsl_budget() -> None:
    assert _total_for({"tools"}) <= WSL_BUDGET_MIB
    assert {"tools"} & {p for s in _services().values() for p in s.get("profiles", [])}


def test_verify_profile_runs_alone_within_the_wsl_budget() -> None:
    assert _total_for({"verify"}) <= WSL_BUDGET_MIB
    assert {"verify"} & {p for s in _services().values() for p in s.get("profiles", [])}


@pytest.mark.parametrize("connector", CONNECTORS)
def test_the_cli_plus_one_connector_fits_the_wsl_budget(connector: str) -> None:
    """You index from a connector by running the cli next to its test server."""
    assert _total_for({"tools", connector}) <= WSL_BUDGET_MIB


def test_the_api_runs_without_extra_privileges() -> None:
    api = _services()["api"]
    assert api.get("cap_drop") == ["ALL"]
    assert "no-new-privileges:true" in api.get("security_opt", [])
    assert not api.get("privileged") and not api.get("cap_add")


def test_every_connector_profile_has_a_service() -> None:
    used = {p for svc in _services().values() for p in svc.get("profiles", [])}
    assert set(CONNECTORS) <= used
