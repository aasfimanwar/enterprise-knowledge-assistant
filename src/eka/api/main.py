"""FastAPI application factory. Phase 0 exposes only a health endpoint."""

from __future__ import annotations

from fastapi import FastAPI

from eka import __version__
from eka.config import Settings, load_profile


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the API. Settings are injectable so tests can override them."""
    settings = settings or Settings()
    profile = load_profile(settings)

    app = FastAPI(title="Enterprise Knowledge Assistant", version=__version__)

    @app.get("/healthz")
    def healthz() -> dict[str, str | int]:
        return {
            "status": "ok",
            "version": __version__,
            "profile": profile.name,
            "embedder_model": profile.embedder_model,
            "embedding_dim": profile.embedding_dim,
        }

    return app


app = create_app()
