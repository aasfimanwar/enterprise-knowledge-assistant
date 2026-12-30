"""The query service (ADR-021): health, identity and an access-filtered retrieval endpoint.

Generation, refusal and streaming arrive in step 4c. Everything that returns data needs a valid
token, and anything that goes wrong closes rather than opens.
"""

from __future__ import annotations

import json
import logging
import math
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Any
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse

from eka import __version__
from eka.api import audit
from eka.api.runtime import Runtime, build_runtime, retriever_state
from eka.api.schemas import (
    ChunkOut,
    CitationOut,
    QueryRequest,
    QueryResponse,
    RetrievalOut,
    UsageOut,
    VersionsOut,
    WhoAmI,
)
from eka.api.security import MAX_BODY_BYTES, BodyLimitMiddleware, bearer_token
from eka.auth.dev_issuer import build_router
from eka.auth.jwks import AuthUnavailableError
from eka.auth.verifier import AuthError, Identity
from eka.cache.semantic import scope_key
from eka.config import Settings, load_profile
from eka.generation.grounded import GroundedAnswer
from eka.llm.base import BudgetExceededError, RateLimitedError
from eka.principals import acl_allows
from eka.retrieval.expand import expand_context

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


#: Sent on every response. The service returns JSON and a few plain-text pages, so nothing here
#: has to allow scripts, frames or other origins. (Strict-Transport-Security is the proxy's job:
#: only it knows whether the connection arrived over TLS.)
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Cross-Origin-Resource-Policy": "same-origin",
}


def create_app(settings: Settings | None = None, runtime: Runtime | None = None) -> FastAPI:
    """Build the API. ``runtime`` is injectable so tests can supply their own index and users."""
    settings = settings or Settings()
    profile = load_profile(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if app.state.runtime is None:
            app.state.runtime = build_runtime(settings)
            _mount_dev_issuer(app, app.state.runtime)
            _record_start(app.state.runtime, profile.name)
        try:
            yield
        finally:
            if app.state.runtime is not None:
                app.state.runtime.close()

    app = FastAPI(
        title="Enterprise Knowledge Assistant",
        version=__version__,
        lifespan=lifespan,
        # The interactive docs load scripts from a public CDN and describe every route to anyone;
        # they are for development (EKA_API_DOCS=1), not for a public address.
        docs_url="/docs" if settings.api_docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if settings.api_docs else None,
    )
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
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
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
            _auth_rejected(rt, request, "missing_token")
            raise ApiError(401, "missing_token", {"WWW-Authenticate": "Bearer"})
        try:
            return rt.verifier.verify(token)
        except AuthError as exc:
            log.info("rejected token: %s", exc.reason)
            _auth_rejected(rt, request, "invalid_token")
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
        problems = [*rt.problems, *filter(None, [rt.telemetry.audit_problem()])]
        return JSONResponse({"status": "not_ready", "problems": problems}, status_code=503)

    @app.get("/metrics", include_in_schema=False)
    def metrics(request: Request) -> Response:
        rt: Runtime | None = request.app.state.runtime
        if rt is None or not rt.telemetry.metrics_enabled:
            return JSONResponse({"error": "not_found"}, status_code=404)
        return Response(
            rt.telemetry.metrics.render(), media_type="text/plain; version=0.0.4; charset=utf-8"
        )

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
    ) -> Any:
        rt: Runtime = request.app.state.runtime
        request_id: str = request.state.request_id
        started = time.perf_counter()
        tel = rt.telemetry
        root = tel.tracer.start(
            "eka.query",
            **{
                "eka.request_id": request_id,
                "eka.subject_hash": tel.pseudonym(identity.subject),
                "eka.retriever": rt.retriever_name,
                "langfuse.user.id": tel.pseudonym(identity.subject),
            },
        )

        @contextmanager
        def stage(name: str) -> Iterator[Any]:
            began = time.perf_counter()
            child = root.child(f"eka.{name}")
            try:
                yield child
            except BaseException as exc:
                child.end(error=type(exc).__name__)
                raise
            else:
                child.end()
            finally:
                tel.metrics.observe("eka_stage_seconds", time.perf_counter() - began, stage=name)

        def done(outcome: str, **extra: Any) -> None:
            latency_ms = (time.perf_counter() - started) * 1000
            audit.emit(
                request_id=request_id,
                subject=identity.subject,
                outcome=outcome,
                latency_ms=latency_ms,
                question=body.question,
                retriever=rt.retriever_name,
                telemetry=tel,
                **extra,
            )
            tel.metrics.inc("eka_requests_total", outcome=outcome)
            tel.metrics.observe("eka_request_seconds", latency_ms / 1000)
            details = extra.get("extra") or {}
            root.set(
                **{
                    "eka.outcome": outcome,
                    "eka.latency_ms": round(latency_ms, 1),
                    "eka.cache.kind": details.get("cache"),
                    "eka.chunks_shown": len(extra.get("shown_chunk_ids") or []),
                    "eka.template_sha": details.get("prompt_sha"),
                    "eka.shadow_cost_usd": details.get("shadow_cost_usd"),
                    "gen_ai.request.model": details.get("model"),
                    "gen_ai.usage.input_tokens": details.get("input_tokens"),
                    "gen_ai.usage.output_tokens": details.get("output_tokens"),
                }
            )
            root.end(error=outcome if outcome.startswith("error") else None)

        retriever = rt.retriever
        if not rt.ready or retriever is None:
            done("not_ready")
            raise ApiError(503, "not_ready")
        allowed, wait = rt.limiter.allow(identity.subject)
        if not allowed:
            done("rate_limited")
            raise ApiError(429, "rate_limited", {"Retry-After": str(max(1, math.ceil(wait)))})
        # The index version is read before retrieval: if documents change while this request
        # runs, its answer is filed under the old version and never served again.
        scope: str | None = None
        if rt.cache is not None and rt.answerer is not None and rt.state is not None:
            with rt.lock:
                scope = scope_key(
                    principals=sorted(identity.principals),
                    index=rt.state.index_version(),
                    prompt=rt.answerer.prompt.sha,
                    model=rt.answerer.role.model,
                    retriever=rt.retriever_name,
                    embedder=rt.embedder_model,
                    threshold=rt.answerer.threshold,
                    top_k=body.top_k,
                )
                with stage("cache_lookup"):
                    hit = _from_cache(rt, scope, body.question, identity.principals, request_id)
            tel.metrics.inc(
                "eka_cache_lookups_total", result="miss" if hit is None else str(hit.cache)
            )
            if hit is not None:
                ids = [c.chunk_id for c in hit.retrieval.chunks]
                done("ok", chunk_ids=ids, shown_chunk_ids=ids, extra={"cache": hit.cache})
                if "text/event-stream" not in request.headers.get("accept", ""):
                    return hit
                meta = {"request_id": request_id, "retrieval": hit.retrieval.model_dump()}
                return StreamingResponse(
                    iter([_sse("meta", meta), _sse("done", hit.model_dump())]),
                    media_type="text/event-stream",
                    headers={"Cache-Control": "no-store"},
                )
        if not rt.slots.acquire(blocking=False):
            done("busy")
            raise ApiError(429, "busy", {"Retry-After": "1"})
        # Streaming applies only when there is a generator to stream from.
        streaming = rt.answerer is not None and "text/event-stream" in request.headers.get(
            "accept", ""
        )
        answered: GroundedAnswer | None = None
        gen_span: Any = None
        gen_started = 0.0
        events: Iterator[tuple[str, str | GroundedAnswer]] | None = None
        first: tuple[str, str | GroundedAnswer] | None = None
        keep_slot = False  # a stream holds its slot until it ends
        try:
            try:
                with stage("retrieve"), rt.lock:
                    result = retriever.retrieve(body.question, identity.principals, body.top_k)
                    if rt.answerer is not None:
                        result.chunks = expand_context(
                            retriever, body.question, identity.principals, result.chunks
                        )
            except Exception:
                log.exception("retrieval failed")
                done("error:retrieval")
                raise ApiError(503, "retrieval_unavailable") from None
            retrieved_ids = [c.chunk_id for c in result.chunks]
            if rt.answerer is not None:
                try:
                    if streaming:
                        # Opening the stream and reading its first event happen before any
                        # response header is sent, so a rate limit is still a clean 429.
                        gen_started = time.perf_counter()
                        gen_span = root.child("eka.generate")
                        try:
                            events = rt.answerer.answer_stream(
                                body.question, result.chunks, result.evidence_score
                            )
                            first = next(events)
                        except BaseException as exc:
                            gen_span.end(error=type(exc).__name__)
                            raise
                    else:
                        with stage("generate"):
                            answered = rt.answerer.answer(
                                body.question, result.chunks, result.evidence_score
                            )
                except (RateLimitedError, BudgetExceededError) as exc:
                    wait = getattr(exc, "retry_after", None) or 60
                    done("error:generation_rate_limited", chunk_ids=retrieved_ids)
                    headers = {"Retry-After": str(math.ceil(wait))}
                    raise ApiError(429, "generation_rate_limited", headers) from None
                except Exception as exc:  # a replay miss, a provider error, anything else
                    log.error("generation failed: %s", type(exc).__name__)
                    done("error:generation", chunk_ids=retrieved_ids)
                    raise ApiError(503, "generation_unavailable") from None
            keep_slot = streaming
        finally:
            if not keep_slot:
                rt.slots.release()

        chunks = _chunks_out(result.chunks)
        if result.acl_dropped:
            log.error("access re-check removed %d chunk(s)", result.acl_dropped)
            tel.metrics.inc("eka_acl_recheck_removed_total", float(result.acl_dropped))
        ids = [c.chunk_id for c in chunks]

        def finish(final: GroundedAnswer | None, ttft_ms: float | None = None) -> QueryResponse:
            extra: dict[str, Any] = {}
            if final is not None:
                extra = {
                    "refused": final.refused,
                    "refusal_reason": final.refusal_reason,
                    "prompt_sha": final.prompt_sha,
                    "model": final.model,
                    "generator_called": final.request_key is not None,
                    "cited_chunk_ids": [
                        final.passages[n - 1].chunk_id for n in final.cited_indexes
                    ],
                    "streamed": streaming,
                    "ttft_ms": None if ttft_ms is None else round(ttft_ms, 1),
                }
                usage = final.response
                in_tok = usage.input_tokens if usage else None
                out_tok = usage.output_tokens if usage else None
                cost = tel.pricing.cost(final.model, in_tok, out_tok) if tel.pricing else None
                extra.update(
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    shadow_cost_usd=None if cost is None else round(cost, 6),
                )
                for direction, count in (("input", in_tok), ("output", out_tok)):
                    if count:
                        tel.metrics.inc("eka_generation_tokens_total", count, direction=direction)
                if cost:
                    tel.metrics.inc("eka_shadow_cost_usd_total", cost)
            done(
                "ok" if final is None or not final.refused else f"refused:{final.refusal_reason}",
                chunk_ids=ids + result.dropped_chunk_ids,
                shown_chunk_ids=ids,
                extra=extra,
            )
            response = _response(rt, request_id, result.collapsed, chunks, final, ttft_ms)
            if rt.cache is not None and scope is not None:
                response.cache = "miss"
                # Refusals and anything the access re-check touched are never kept.
                if final is not None and not final.refused and not result.acl_dropped:
                    with rt.lock:
                        rt.cache.store(body.question, scope, response.model_dump(mode="json"))
            return response

        if not streaming or events is None or first is None:
            return finish(answered)

        def stream_events() -> Iterator[bytes]:
            ttft: float | None = None
            try:
                meta = RetrievalOut(
                    retriever=rt.retriever_name,
                    chunks=chunks,
                    duplicates_collapsed=result.collapsed,
                )
                yield _sse("meta", {"request_id": request_id, "retrieval": meta.model_dump()})
                item: tuple[str, str | GroundedAnswer] = first
                final: GroundedAnswer | None = None
                while True:
                    kind, payload = item
                    if kind == "token":
                        if ttft is None:
                            ttft = (time.perf_counter() - started) * 1000
                        yield _sse("token", {"text": payload})
                    else:
                        final = payload if isinstance(payload, GroundedAnswer) else None
                        break
                    item = next(events)
                if final is None:
                    raise RuntimeError("the stream ended without a final answer")
                gen_span.end()
                tel.metrics.observe(
                    "eka_stage_seconds", time.perf_counter() - gen_started, stage="generate"
                )
                yield _sse("done", finish(final, ttft).model_dump())
            except GeneratorExit:  # the client went away mid-answer
                gen_span.end(error="client_closed")
                done("client_closed", chunk_ids=ids, shown_chunk_ids=ids)
                raise
            except Exception as exc:  # a failure after the first byte: say so in-band
                log.error("stream failed: %s", type(exc).__name__)
                gen_span.end(error=type(exc).__name__)
                done("error:stream", chunk_ids=ids, shown_chunk_ids=ids)
                yield _sse("error", {"error": "generation_unavailable", "request_id": request_id})
            finally:
                rt.slots.release()

        return StreamingResponse(
            stream_events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    return app


def _from_cache(
    rt: Runtime, scope: str, question: str, principals: frozenset[str], request_id: str
) -> QueryResponse | None:
    """A cached answer, only if the caller may still read every chunk it was built from."""
    assert rt.cache is not None and rt.state is not None  # noqa: S101  checked by the caller
    found = rt.cache.lookup(question, scope)
    if found is None:
        return None
    payload, kind = found
    response = QueryResponse.model_validate(payload)
    for chunk in response.retrieval.chunks:
        stored = rt.state.chunk_payload(chunk.chunk_id)
        acl = rt.state.acl_for(stored["doc_id"]) if stored else None
        if acl is None or not acl_allows(acl, principals):
            log.error("cached answer refers to a chunk the caller may not read; ignoring it")
            return None
    response.request_id = request_id
    response.cache = kind
    response.usage = None  # no model call was made for this request
    return response


def _auth_rejected(rt: Runtime, request: Request, reason: str) -> None:
    """Record a refused token. The token itself, and the caller's address, are not kept."""
    audit.emit_event(
        "auth_rejected",
        rt.telemetry,
        request_id=getattr(request.state, "request_id", None),
        reason=reason,
        path=request.url.path,
    )
    rt.telemetry.metrics.inc("eka_auth_rejected_total")


def _record_start(rt: Runtime, profile: str) -> None:
    index_version = None
    if rt.retriever is not None:
        index_version = retriever_state(rt.retriever).index_version()
    audit.emit_event(
        "service_start",
        rt.telemetry,
        version=__version__,
        profile=profile,
        retriever=rt.retriever_name,
        embedder=rt.embedder_model,
        generation=rt.generation_mode,
        cache=rt.cache is not None,
        tracing=rt.telemetry.tracer.enabled,
        index_version=index_version,
        ready=rt.ready,
    )


def _sse(event: str, data: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


def _chunks_out(chunks: list[Any]) -> list[ChunkOut]:
    return [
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
        for i, c in enumerate(chunks, start=1)
    ]


def _response(
    rt: Runtime,
    request_id: str,
    collapsed: int,
    chunks: list[ChunkOut],
    answered: GroundedAnswer | None,
    ttft_ms: float | None = None,
) -> QueryResponse:
    response = QueryResponse(
        request_id=request_id,
        retrieval=RetrievalOut(
            retriever=rt.retriever_name, chunks=chunks, duplicates_collapsed=collapsed
        ),
    )
    if answered is None:
        return response
    passages = answered.passages
    response.answer = answered.text
    response.refused = answered.refused
    response.refusal_reason = answered.refusal_reason
    response.citations = [
        CitationOut(
            n=n,
            doc_id=passages[n - 1].doc_id,
            uri=passages[n - 1].uri,
            title=passages[n - 1].title,
            locator=passages[n - 1].locator,
            version=passages[n - 1].version,
            is_current=passages[n - 1].is_current,
        )
        for n in answered.cited_indexes
    ]
    if answered.response is not None:
        response.usage = UsageOut(
            input_tokens=answered.response.input_tokens or 0,
            output_tokens=answered.response.output_tokens or 0,
            time_to_first_token_ms=None if ttft_ms is None else round(ttft_ms, 1),
        )
    response.versions = VersionsOut(
        prompt=answered.prompt,
        prompt_sha=answered.prompt_sha,
        model=answered.model,
        retriever=rt.retriever_name,
        embedder=rt.embedder_model,
    )
    return response


def _mount_dev_issuer(app: FastAPI, runtime: Runtime) -> None:
    if runtime.dev_issuer is not None:
        prefix = urlparse(runtime.dev_issuer.issuer).path
        app.include_router(build_router(runtime.dev_issuer), prefix=prefix)


app = create_app()
