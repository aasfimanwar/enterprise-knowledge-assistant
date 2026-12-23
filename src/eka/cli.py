"""Command line interface: ``eka doctor | corpus | ingest | query | status | eval``."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

from eka.config import Settings, load_profile
from eka.connectors.base import Connector, ConnectorError
from eka.connectors.cli import add_connectors_parser, add_source_flags, cmd_connectors
from eka.connectors.local_files import LocalFilesConnector
from eka.embedding.base import Embedder
from eka.embedding.hashing import HashingEmbedder
from eka.evals.cli import add_eval_parser, cmd_eval
from eka.ingestion.chunking import STRATEGIES, ChunkConfig
from eka.ingestion.pipeline import IngestPipeline
from eka.ingestion.state import StateDb
from eka.observability.cli import (
    add_observability_parsers,
    cmd_audit,
    cmd_auth,
    cmd_loadtest,
)
from eka.principals import load_directory, principals_for
from eka.retrieval.factory import DEFAULT_RETRIEVER, RETRIEVER_CHOICES, build_retriever
from eka.sysinfo import peak_memory_mib
from eka.vectorstore.base import IndexSpec
from eka.vectorstore.cli import add_pinecone_parser, cmd_pinecone
from eka.vectorstore.qdrant_local import QdrantLocalStore

PROFILE_CHOICES = ("lite", "full", "hashing")
log = logging.getLogger(__name__)

DEFAULT_CORPUS = Path("corpus/synthetic")


def make_embedder(profile: str, data_dir: Path) -> Embedder:
    if profile == "hashing":
        return HashingEmbedder()
    from eka.embedding.fastembed_embedder import FastEmbedEmbedder

    model = load_profile(Settings(profile=profile)).embedder_model
    return FastEmbedEmbedder(model_name=model, cache_dir=data_dir / "models")


def index_paths(data_dir: Path, profile: str) -> tuple[Path, Path]:
    return data_dir / "index" / profile, data_dir / "state" / f"{profile}.db"


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--profile",
        choices=PROFILE_CHOICES,
        default="lite",
        help="embedding profile (hashing is offline/test only)",
    )
    p.add_argument("--data-dir", type=Path, default=Path("data"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="eka", description="Enterprise Knowledge Assistant")
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor", help="check this machine can run the pipeline")
    doctor.add_argument("--data-dir", type=Path, default=Path("data"))
    doctor.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)

    corpus = sub.add_parser("corpus", help="synthetic and public corpus tools")
    csub = corpus.add_subparsers(dest="corpus_command", required=True)
    gen = csub.add_parser("generate", help="(re)generate the synthetic corpus")
    gen.add_argument("--out", type=Path, default=DEFAULT_CORPUS)
    gen.add_argument("--seed", type=int, default=2025)
    gen.add_argument(
        "--truth",
        type=Path,
        default=None,
        help="where planted answers go (default: ../ground_truth)",
    )
    ver = csub.add_parser("verify", help="check files against manifest hashes")
    ver.add_argument("--dir", type=Path, default=DEFAULT_CORPUS)
    sheet = csub.add_parser("calibration-sheet", help="write the 30-case labelling sheet")
    sheet.add_argument("--truth", type=Path, default=Path("corpus/ground_truth"))
    sheet.add_argument("--out", type=Path, default=Path("data/labelling"))
    sheet.add_argument("--seed", type=int, default=2025)
    pub = csub.add_parser("fetch-public", help="download the public PDFs to data/public")
    pub.add_argument("--manifest", type=Path, default=Path("corpus/public/manifest.yaml"))
    pub.add_argument("--dest", type=Path, default=Path("data/public"))
    pub.add_argument("--only", nargs="*", default=None, help="slugs to fetch")

    ing = sub.add_parser("ingest", help="parse, chunk, embed and index a corpus folder")
    _add_common(ing)
    ing.add_argument(
        "--corpus", type=Path, action="append", help="folder with manifest.jsonl (repeatable)"
    )
    ing.add_argument(
        "--from",
        dest="origin",
        choices=["local", "sharepoint", "s3", "sftp", "smb"],
        default="local",
        help="where the documents are; anything but local needs config/connectors.yaml",
    )
    add_source_flags(ing)
    ing.add_argument("--chunk-strategy", choices=STRATEGIES, default="recursive")
    ing.add_argument("--max-words", type=int, default=180)
    ing.add_argument("--overlap", type=int, default=30)
    ing.add_argument("--contextual-header", action="store_true")

    qry = sub.add_parser("query", help="retrieve chunks for a question as a given user")
    _add_common(qry)
    qry.add_argument("question")
    qry.add_argument(
        "--as", dest="user", default="bob", help="user id from principals.json, or 'anonymous'"
    )
    qry.add_argument("--directory", type=Path, default=DEFAULT_CORPUS / "principals.json")
    qry.add_argument("--top-k", type=int, default=5)
    qry.add_argument("--include-superseded", action="store_true")
    qry.add_argument("--retriever", choices=RETRIEVER_CHOICES, default=DEFAULT_RETRIEVER)

    stat = sub.add_parser("status", help="show index and sync state")
    _add_common(stat)

    add_eval_parser(sub, _add_common)
    add_pinecone_parser(sub, _add_common)
    add_connectors_parser(sub, add_source_flags)
    add_observability_parsers(sub, _add_common)
    return parser


def cmd_doctor(args: argparse.Namespace) -> int:
    from eka.doctor import run_doctor

    checks = run_doctor(args.data_dir, args.corpus)
    for c in checks:
        print(f"[{c.status:4}] {c.name}: {c.detail}")
    return 1 if any(c.status == "fail" for c in checks) else 0


def cmd_corpus(args: argparse.Namespace) -> int:
    if args.corpus_command == "generate":
        from eka.corpus.generate import generate_corpus, write_corpus

        corpus = generate_corpus(args.seed)
        truth = write_corpus(corpus, args.out, args.truth)
        print(
            f"wrote {len(corpus.files)} documents, {len(corpus.facts)} planted facts "
            f"and {len(corpus.traps)} traps to {args.out} (answers in {truth})"
        )
        return 0
    if args.corpus_command == "verify":
        from eka.corpus.generate import verify_corpus

        problems = verify_corpus(args.dir)
        for problem in problems:
            print(problem)
        print("ok" if not problems else f"{len(problems)} problem(s)")
        return 1 if problems else 0
    if args.corpus_command == "calibration-sheet":
        import json

        from eka.corpus.calibration import write_sheet

        facts = [
            json.loads(line)
            for line in (args.truth / "planted_facts.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        cases = write_sheet(args.out, facts, args.seed)
        print(f"wrote {len(cases)} cases to {args.out} (read labelling_instructions.md first)")
        return 0
    from eka.corpus.public import fetch_all

    results = fetch_all(
        args.manifest,
        args.dest,
        args.manifest.with_name("manifest.lock.json"),
        only=set(args.only) if args.only else None,
    )
    for r in results:
        print(f"{r.status:16} {r.slug} {r.detail}")
    bad = [r for r in results if r.status in {"error", "changed-upstream"}]
    print(f"{len(results) - len(bad)} ok/cached, {len(bad)} need attention")
    return 1 if bad else 0


def _connectors(args: argparse.Namespace, corpora: list[Path]) -> list[tuple[str, Connector]]:
    if args.origin == "local":
        return [(root.name, LocalFilesConnector(root, source=root.name)) for root in corpora]
    from eka.config import Settings
    from eka.connectors.config import build_connector, load_connectors_config

    connector = build_connector(
        args.origin,
        Settings(),
        load_connectors_config(),
        source=args.source_name,
        accept_new_host_key=args.accept_new_host_key,
    )
    return [(args.source_name or args.origin, connector)]


def _sanitiser() -> Any:
    """The sanitiser the policy in config/security.yaml asks for, or None if it is switched off."""
    from eka.security.policy import load_security_policy
    from eka.security.sanitize import Sanitiser

    policy = load_security_policy()
    return Sanitiser(policy) if policy.sanitise_on_ingest else None


def _audit_ingest(args: argparse.Namespace, label: str, report: Any, state: StateDb) -> None:
    """One audit record per ingest run: what changed in the index, and the index's new version."""
    from eka.api.audit import emit_event
    from eka.config import Settings
    from eka.observability.audit import AuditLog
    from eka.observability.telemetry import Telemetry

    try:
        settings = Settings()
        if not settings.audit_enabled:
            return
        telemetry = Telemetry(audit=AuditLog(settings.audit_dir, stream="cli"))
    except (OSError, ValueError):
        # The run already succeeded; an unusable audit setup must not turn that into a failure.
        log.warning("audit log could not be opened; this ingest run is not recorded")
        return
    emit_event(
        "ingest",
        telemetry,
        run_id=report.run_id,
        origin=args.origin,
        source=label,
        profile=args.profile,
        seen=report.seen,
        added=report.added,
        updated=report.updated,
        unchanged=report.unchanged,
        deleted=report.deleted,
        failed=report.failed,
        redactions=dict(report.redactions),
        injections_removed=dict(report.injections),
        sanitised_documents=len(report.sanitised_documents),
        index_version=state.index_version(),
    )


def cmd_ingest(args: argparse.Namespace) -> int:
    corpora = args.corpus or [DEFAULT_CORPUS]
    index_dir, state_path = index_paths(args.data_dir, args.profile)
    embedder = make_embedder(args.profile, args.data_dir)
    cfg = ChunkConfig(
        strategy=args.chunk_strategy,
        max_words=args.max_words,
        overlap_words=args.overlap,
        contextual_header=args.contextual_header,
    )
    store = QdrantLocalStore(index_dir)
    state = StateDb(state_path)
    started = time.perf_counter()
    try:
        sanitiser = _sanitiser()
        for label, connector in _connectors(args, corpora):
            try:
                report = IngestPipeline(
                    connector, store, embedder, state, cfg, sanitiser=sanitiser
                ).run()
            except ConnectorError as exc:
                # Nothing was changed: a source that cannot be listed in full is never half-applied.
                print(f"[{label}] connector error, index left as it was: {exc}", file=sys.stderr)
                return 1
            finally:
                close = getattr(getattr(connector, "fs", None), "close", None)
                if close is not None:
                    close()
            _audit_ingest(args, label, report, state)
            print(
                f"[{label}] seen={report.seen} added={report.added} "
                f"updated={report.updated} unchanged={report.unchanged} "
                f"deleted={report.deleted} failed={report.failed} "
                f"chunks+={report.chunks_upserted} chunks-={report.chunks_deleted}"
            )
            for uri, stage, error in report.failures:
                print(f"  failed {uri} at {stage}: {error[:120]}")
            if report.sanitised_documents:
                print(
                    f"  sanitised {len(report.sanitised_documents)} documents: "
                    f"personal data replaced {dict(report.redactions)}; "
                    f"instruction-like text removed {dict(report.injections)}; "
                    f"invisible characters removed {report.invisible_removed}"
                )
        print(
            f"superseded flags changed: {report.superseded_changes}; "
            f"near-duplicate pairs: {len(report.near_duplicates)}"
        )
        print(
            f"index {index_dir} now holds {store.count()} chunks "
            f"({embedder.model_name}, {embedder.runtime})"
        )
        peak = peak_memory_mib()
        print(
            f"elapsed {time.perf_counter() - started:.1f}s; peak memory "
            + (f"{peak:.0f} MiB" if peak is not None else "unavailable")
            + " (note both in RESULTS.md, with the profile)"
        )
    finally:
        store.close()
        state.close()
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    index_dir, state_path = index_paths(args.data_dir, args.profile)
    if not state_path.exists():
        print(
            f"no index for profile {args.profile!r}; run: eka ingest --profile {args.profile}",
            file=sys.stderr,
        )
        return 2
    if args.user == "anonymous":
        principals = frozenset({"*"})
    else:
        try:
            principals = principals_for(load_directory(args.directory).get(args.user))
        except (KeyError, OSError) as exc:
            print(f"cannot resolve user {args.user!r}: {exc}", file=sys.stderr)
            return 2
    embedder = make_embedder(args.profile, args.data_dir)
    store = QdrantLocalStore(index_dir)
    state = StateDb(state_path)
    try:
        # Refuses to query an index that was built with a different embedder.
        store.ensure_index(IndexSpec(embedder.model_name, embedder.runtime, embedder.dim))
        retriever = build_retriever(
            args.retriever,
            embedder=embedder,
            store=store,
            state=state,
            profile=args.profile,
            data_dir=args.data_dir,
        )
        result = retriever.retrieve(
            args.question, principals, args.top_k, current_only=not args.include_superseded
        )
        print(f"as {args.user}: {len(result.chunks)} result(s)")
        for rank, c in enumerate(result.chunks, start=1):
            flag = "" if c.is_current else " [superseded]"
            snippet = " ".join(c.text.split())[:220]
            print(f"{rank}. {c.score:.3f} [{c.sensitivity}] {c.title}{flag}")
            print(f"   {c.uri} | {c.locator}")
            print(f"   {snippet}")
        if result.acl_dropped:
            print(f"WARNING: {result.acl_dropped} store result(s) rejected by the access re-check")
    finally:
        store.close()
        state.close()
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    index_dir, state_path = index_paths(args.data_dir, args.profile)
    if not state_path.exists():
        print(f"no state for profile {args.profile!r}")
        return 2
    state = StateDb(state_path)
    store = QdrantLocalStore(index_dir)
    try:
        for key, value in state.counts().items():
            print(f"{key}: {value}")
        print(f"vectors in store: {store.count()}")
        for row in state.failures():
            print(
                f"dlq: {row['uri']} ({row['stage']}, attempts {row['attempts']}): "
                f"{row['error'][:100]}"
            )
    finally:
        store.close()
        state.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=os.environ.get("EKA_LOG_LEVEL", "WARNING"),
        format="%(levelname)s %(name)s: %(message)s",
    )
    args = build_parser().parse_args(argv)
    handlers = {
        "doctor": cmd_doctor,
        "corpus": cmd_corpus,
        "ingest": cmd_ingest,
        "query": cmd_query,
        "status": cmd_status,
        "eval": cmd_eval,
        "pinecone": cmd_pinecone,
        "connectors": cmd_connectors,
        "audit": cmd_audit,
        "auth": cmd_auth,
        "loadtest": cmd_loadtest,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
