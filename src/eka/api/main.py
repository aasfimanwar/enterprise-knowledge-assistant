"""The query service (ADR-021): health, identity and an access-filtered retrieval endpoint.

Generation, refusal and streaming arrive in step 4c. Everything that returns data needs a valid
token, and anything that goes wrong closes rather than opens.
"""

from __future__ import annotations

import logging
import math
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from eka import __version__
from eka.api import audit
from eka.api.runtime import Runtime, build_runtime
from eka.api.schemas import ChunkOut, QueryRequest, QueryResponse, RetrievalOut, WhoAmI
from eka.api.security import MAX_BODY_BYTES, BodyLimitMiddleware, bearer_token
from eka.auth.dev_issuer import build_router
from eka.auth.jwks import AuthUnavailableError
from eka.auth.verifier import AuthError, Identity
from eka.config import Settings, load_profile

log = logging.getLogger(__name__)


class ApiError(Exception):
    def __init__(self, status: int, code: str, headers: dict[str, str] | None = None) -> None:
        super().__init__(code)
        self.status = status
        self.code = code
        self.headers = headers or {}


def _error(request: Request, status: int, code: str, headers: dict[str, str] | None = None) -> Any:
    body = {"error": code, "request_id": getattr(request.state, "request_id", None)}
    return JSONResponse(body, status_code=status, headers=headers)


def create_app(settings: Settings | None = None, runtime: Runtime | None = None) -> FastAPI:
    """Build the API. ``runtime`` is injectable so tests can supply their own index and users."""
    settings = settings or Settings()
    profile = load_profile(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if app.state.runtime is None:
            app.state.runtime = build_runtime(settings)
            _mount_dev_issuer(app, app.state.runtime)
        try:
            yield
        finally:
            if app.state.runtime is not None:
                app.state.runtime.close()

    app = FastAPI(title="Enterprise Knowledge Assistant", version=__version__, lifespan=lifespan)
    app.state.runtime = runtime
    if runtime is not None:
        _mount_dev_issuer(app, runtime)

    app.add_middleware(BodyLimitMiddleware, max_bytes=MAX_BODY_BYTES)

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        # Always our own id: a client-supplied one could be used to forge or inject log lines.
        request.state.request_id = uuid.uuid4().hex
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        if request.url.path.startswith("/v1/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(ApiError)
    async def api_error(request: Request, exc: ApiError) -> Any:
        return _error(request, exc.status, exc.code, exc.headers)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> Any:
        # Field names and messages only: the default response echoes the submitted input.
        fields = [{"field": ".".join(str(p) for p in e["loc"][1:]), "problem": e["msg"]}
                  for e in exc.errors()]  # fmt: skip
        body = {"error": "invalid_request", "fields": fields,
                "request_id": getattr(request.state, "request_id", None)}  # fmt: skip
        return JSONResponse(body, status_code=422)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception) -> Any:
        log.exception("unhandled error", exc_info=exc)
        return _error(request, 500, "internal")

    def identity_dep(request: Request) -> Identity:
        rt: Runtime | None = request.app.state.runtime
        if rt is None or rt.verifier is None:
            raise ApiError(503, "auth_unavailable")
        token = bearer_token(request.headers.get("authorization"))
        if token is None:
            raise ApiError(401, "missing_token", {"WWW-Authenticate": "Bearer"})
        try:
            return rt.verifier.verify(token)
        except AuthError as exc:
            log.info("rejected token: %s", exc.reason)
            raise ApiError(
                401, "invalid_token", {"WWW-Authenticate": 'Bearer error="invalid_token"'}
            ) from None
        except AuthUnavailableError:
            log.error("signing keys unavailable")
            raise ApiError(503, "auth_unavailable") from None

    @app.get("/healthz")
    def healthz() -> dict[str, str | int]:
        return {
            "status": "ok",
            "version": __version__,
            "profile": profile.name,
            "embedder_model": profile.embedder_model,
            "embedding_dim": profile.embedding_dim,
        }

    @app.get("/readyz")
    def readyz(request: Request) -> JSONResponse:
        rt: Runtime | None = request.app.state.runtime
        if rt is None:
            return JSONResponse({"status": "starting"}, status_code=503)
        if rt.ready:
            return JSONResponse({"status": "ready", "retriever": rt.retriever_name})
        return JSONResponse({"status": "not_ready", "problems": rt.problems}, status_code=503)

    @app.get("/v1/whoami", response_model=WhoAmI)
    def whoami(identity: Identity = Depends(identity_dep)) -> WhoAmI:  # noqa: B008
        return WhoAmI(
            subject=identity.subject,
            name=identity.name,
            groups=list(identity.groups),
            principals=sorted(identity.principals),
            issuer=identity.issuer,
            expires_at=identity.expires_at,
        )

    @app.post("/v1/query", response_model=QueryResponse)
    def query(
        body: QueryRequest,
        request: Request,
        identity: Identity = Depends(identity_dep),  # noqa: B008
    ) -> QueryResponse:
        rt: Runtime = request.app.state.runtime
        request_id: str = request.state.request_id
        started = time.perf_counter()

        def done(outcome: str, **extra: Any) -> None:
            audit.emit(
                request_id=request_id,
                subject=identity.subject,
                outcome=outcome,
                latency_ms=(time.perf_counter() - started) * 1000,
                question=body.question,
                retriever=rt.retriever_name,
                **extra,
            )

        retriever = rt.retriever
        if not rt.ready or retriever is None:
            done("not_ready")
            raise ApiError(503, "not_ready")
        allowed, wait = rt.limiter.allow(identity.subject)
        if not allowed:
            done("rate_limited")
            raise ApiError(429, "rate_limited", {"Retry-After": str(max(1, math.ceil(wait)))})
        if not rt.slots.acquire(blocking=False):
            done("busy")
            raise ApiError(429, "busy", {"Retry-After": "1"})
        try:
            with rt.lock:
                result = retriever.retrieve(body.question, identity.principals, body.top_k)
        except Exception:
            log.exception("retrieval failed")
            done("error:retrieval")
            raise ApiError(503, "retrieval_unavailable") from None
        finally:
            rt.slots.release()

        chunks = [
            ChunkOut(
                n=i,
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                uri=c.uri,
                title=c.title,
                locator=c.locator,
                version=c.version,
                is_current=c.is_current,
                score=round(c.score, 6),
                text=c.text,
            )
            for i, c in enumerate(result.chunks, start=1)
        ]
        if result.acl_dropped:
            log.error("access re-check removed %d chunk(s)", result.acl_dropped)
        ids = [c.chunk_id for c in chunks]
        done("ok", chunk_ids=ids + result.dropped_chunk_ids, shown_chunk_ids=ids)
        return QueryResponse(
            request_id=request_id,
            retrieval=RetrievalOut(
                retriever=rt.retriever_name, chunks=chunks, duplicates_collapsed=result.collapsed
            ),
        )

    return app


def _mount_dev_issuer(app: FastAPI, runtime: Runtime) -> None:
    if runtime.dev_issuer is not None:
        prefix = urlparse(runtime.dev_issuer.issuer).path
        app.include_router(build_router(runtime.dev_issuer), prefix=prefix)


app = create_app()
