"""Everything the API needs at run time, built once at start-up.

Each piece is built on its own and a failure is recorded as a readiness problem rather than
raised: the process still starts so ``/healthz`` and ``/readyz`` can say what is wrong, while every
data endpoint refuses to serve (fail closed, ADR-021).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from eka import __version__
from eka.api.security import RateLimiter
from eka.auth.dev_issuer import DevIssuer
from eka.auth.jwks import AuthUnavailableError
from eka.auth.setup import AuthConfigError, build_auth
from eka.auth.verifier import TokenVerifier
from eka.cache.semantic import SemanticCache, build_cache
from eka.config import ModelProfile, Settings, load_profile
from eka.generation.grounded import GroundedAnswerer
from eka.generation.threshold import ThresholdError, load_threshold
from eka.llm.budget import RequestBudget
from eka.llm.config import LLM_CONFIG, load_llm_config
from eka.llm.factory import MissingKeyError, build_client
from eka.observability.telemetry import Telemetry, build_telemetry
from eka.principals import Directory, load_directory
from eka.security.output import default_cleaner

log = logging.getLogger(__name__)


@dataclass
class Runtime:
    profile: ModelProfile
    verifier: TokenVerifier | None
    dev_issuer: DevIssuer | None
    retriever: Any | None
    retriever_name: str
    limiter: RateLimiter
    max_concurrent: int
    answerer: GroundedAnswerer | None = None
    cache: SemanticCache | None = None
    #: The source of truth for document versions and access lists (used by the cache).
    state: Any | None = None
    telemetry: Telemetry = field(default_factory=Telemetry)
    generation_mode: str = "off"
    embedder_model: str = ""
    problems: list[str] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)
    slots: threading.BoundedSemaphore = field(init=False)
    closers: list[Callable[[], None]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.slots = threading.BoundedSemaphore(self.max_concurrent)

    @property
    def ready(self) -> bool:
        generation_ok = self.generation_mode == "off" or self.answerer is not None
        return (
            not self.problems
            and self.telemetry.audit_problem() is None
            and self.verifier is not None
            and self.retriever is not None
            and generation_ok
        )

    def close(self) -> None:
        for closer in self.closers:
            try:
                closer()
            except Exception:  # shutting down: nothing useful to do with the error
                log.exception("error while closing a resource")


def build_runtime(settings: Settings) -> Runtime:
    profile = load_profile(settings)
    problems: list[str] = []
    closers: list[Callable[[], None]] = []

    directory: Directory | None = None
    try:
        directory = load_directory(settings.directory_path)
    except (OSError, ValueError):
        if settings.dev_issuer:
            problems.append(f"user directory not readable at {settings.directory_path}")

    verifier: TokenVerifier | None = None
    dev_issuer: DevIssuer | None = None
    try:
        verifier, dev_issuer = build_auth(settings, directory)
    except (AuthConfigError, AuthUnavailableError) as exc:
        problems.append(f"authentication: {exc}")

    retriever: Any | None = None
    embedder: Any | None = None
    try:
        retriever, embedder = _build_retriever(settings, closers, problems)
    except Exception:  # the store, model or index could be missing or mismatched
        log.exception("could not build the retriever")
        problems.append("index: could not open the index (see the service log)")

    answerer: GroundedAnswerer | None = None
    if settings.generation_mode != "off":
        answerer = _build_answerer(settings, embedder, problems)

    cache: SemanticCache | None = None
    state: Any | None = None
    if settings.cache != "off" and answerer is not None and embedder is not None:
        state = retriever_state(retriever)
        cache = build_cache(settings, embedder)

    telemetry, telemetry_problems = build_telemetry(settings, __version__)
    problems.extend(telemetry_problems)
    closers.append(lambda: getattr(telemetry.tracer, "shutdown", lambda: None)())

    for problem in problems:
        log.error("not ready: %s", problem)
    return Runtime(
        profile=profile,
        verifier=verifier,
        dev_issuer=dev_issuer,
        retriever=retriever,
        retriever_name=settings.retriever,
        limiter=RateLimiter(settings.rate_limit_per_min, settings.rate_burst),
        max_concurrent=settings.max_concurrent_queries,
        answerer=answerer,
        cache=cache,
        state=state,
        telemetry=telemetry,
        generation_mode=settings.generation_mode,
        embedder_model=embedder.model_name if embedder is not None else "",
        problems=problems,
        closers=closers,
    )


def retriever_state(retriever: Any) -> Any:
    """The state database behind a retriever (hybrid retrievers wrap the dense one)."""
    return getattr(retriever, "dense", retriever).state


def _build_retriever(
    settings: Settings, closers: list[Callable[[], None]], problems: list[str]
) -> tuple[Any | None, Any | None]:
    from eka.cli import index_paths, make_embedder
    from eka.ingestion.state import StateDb
    from eka.retrieval.factory import build_retriever
    from eka.vectorstore.base import IndexSpec
    from eka.vectorstore.qdrant_local import QdrantLocalStore

    index_dir, state_path = index_paths(settings.data_dir, settings.profile)
    if not state_path.exists():
        problems.append(f"index: none for profile {settings.profile!r}; run `eka ingest` first")
        return None, None
    embedder = make_embedder(settings.profile, settings.data_dir)
    store = QdrantLocalStore(index_dir)
    state = StateDb(state_path)
    closers.extend([store.close, state.close])
    store.ensure_index(IndexSpec(embedder.model_name, embedder.runtime, embedder.dim))
    retriever = build_retriever(
        settings.retriever,
        embedder=embedder,
        store=store,
        state=state,
        profile=settings.profile,
        data_dir=settings.data_dir,
    )
    return retriever, embedder


def _build_answerer(
    settings: Settings, embedder: Any | None, problems: list[str]
) -> GroundedAnswerer | None:
    """Generation needs the index, a threshold calibrated for this embedder and a model client.
    Anything missing is a readiness problem: the service does not answer without all three."""
    mode = settings.generation_mode
    if mode == "off":
        return None
    if embedder is None:
        problems.append("generation: needs a working index first")
        return None
    try:
        threshold = load_threshold(
            settings.refusal_threshold_path,
            embedder_model=embedder.model_name,
            embedding_dim=embedder.dim,
        )
        llm = load_llm_config(settings.llm_config_path or LLM_CONFIG)
        budget = RequestBudget(settings.data_dir / "llm_budget.json", llm.requests_per_day)
        client = build_client(llm.generator, settings, mode, settings.cassette_path, budget)
    except (ThresholdError, MissingKeyError, ValueError, OSError) as exc:
        problems.append(f"generation: {exc}")
        return None
    return GroundedAnswerer(
        client, llm.generator, threshold=threshold.threshold, cleaner=default_cleaner()
    )
