"""The production files keep the exposure rules: one door, TLS, nothing for the operator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
COMPOSE = yaml.safe_load((ROOT / "deploy" / "docker-compose.prod.yml").read_text())
CADDY = (ROOT / "deploy" / "Caddyfile").read_text()
SERVICES: dict[str, dict[str, Any]] = COMPOSE["services"]


def test_only_the_proxy_publishes_ports() -> None:
    published = {n: s["ports"] for n, s in SERVICES.items() if s.get("ports")}
    assert set(published) == {"caddy"}
    assert {p.split(":")[1].split("/")[0] for p in published["caddy"]} == {"80", "443"}


def test_the_api_cannot_mint_tokens_and_has_no_developer_surface() -> None:
    env = SERVICES["api"]["environment"]
    assert env["EKA_DEV_ISSUER"] == "0"
    assert "EKA_API_DOCS" not in env
    assert env["EKA_OIDC_JWKS_FILE"].startswith("/run/keys/")
    assert "secrets/demo-jwks.json" in "".join(SERVICES["api"]["volumes"])
    assert "demo-signing-key" not in str(COMPOSE)  # the private key is never mounted


def test_every_service_is_limited_restarts_and_the_exposed_ones_drop_privileges() -> None:
    for name, service in SERVICES.items():
        assert service.get("mem_limit"), name
        assert service.get("restart") == "unless-stopped", name
    for name in ("caddy", "api"):
        assert SERVICES[name]["cap_drop"] == ["ALL"]
        assert "no-new-privileges:true" in SERVICES[name]["security_opt"]
    assert SERVICES["caddy"]["cap_add"] == ["NET_BIND_SERVICE"]


def test_required_settings_fail_loudly_when_missing() -> None:
    text = (ROOT / "deploy" / "docker-compose.prod.yml").read_text()
    assert "${EKA_DOMAIN:?" in text and "${EKA_OIDC_ISSUER:?" in text


def test_the_proxy_hides_operator_endpoints_and_does_not_break_streaming() -> None:
    for path in ("/metrics", "/dev-issuer", "/docs", "/openapi.json"):
        assert path in CADDY
    assert "respond @private 404" in CADDY
    assert "Strict-Transport-Security" in CADDY
    assert "flush_interval -1" in CADDY
    assert "max_size 64KB" in CADDY
    assert "encode " not in CADDY  # compression would hold back streamed words
