"""``eka pinecone push | parity``: manual commands. CI never calls Pinecone (ADR-006)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from eka.config import PROFILES_DIR, Settings
from eka.llm.budget import RequestBudget
from eka.vectorstore.base import EmbedderMismatchError, IndexSpec, VectorStoreError

PINECONE_CONFIG = PROFILES_DIR.parent / "pinecone.yaml"


class PineconeConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    api_version: str
    control_url: str
    indexes: dict[str, str]
    requests_per_day: int


def load_pinecone_config(path: Path = PINECONE_CONFIG) -> PineconeConfig:
    return PineconeConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def add_pinecone_parser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
    add_common: Callable[[argparse.ArgumentParser], None],
) -> None:
    pc = sub.add_parser("pinecone", help="copy the index to Pinecone and compare (manual)")
    commands = pc.add_subparsers(dest="pinecone_command", required=True)
    for name, text in (
        ("push", "replace the namespace with a copy of the local index"),
        ("parity", "ask restricted questions on both stores and compare"),
    ):
        p = commands.add_parser(name, help=text)
        add_common(p)
        p.add_argument("--namespace", default="manual")
        if name == "parity":
            p.add_argument("--corpus", type=Path, default=Path("corpus/synthetic"))
            p.add_argument("--golden", type=Path, default=Path("evals/golden_v2.jsonl"))
            p.add_argument("--limit", type=int, default=None, help="restricted cases to ask")


def cmd_pinecone(args: argparse.Namespace) -> int:
    from eka.cli import index_paths, make_embedder
    from eka.evals import golden as gold
    from eka.evals.metrics import AccessOracle
    from eka.ingestion.state import StateDb
    from eka.principals import load_directory
    from eka.retrieval.baseline import DenseRetriever
    from eka.vectorstore.parity import push, run_parity
    from eka.vectorstore.pinecone import PineconeStore
    from eka.vectorstore.qdrant_local import QdrantLocalStore

    config = load_pinecone_config()
    settings = Settings()
    key = settings.pinecone_api_key
    if key is None or not key.get_secret_value().strip():
        print("EKA_PINECONE_API_KEY is not set; add it to .env (never commit it)", file=sys.stderr)
        return 2
    if args.profile not in config.indexes:
        print(f"no Pinecone index configured for profile {args.profile!r}", file=sys.stderr)
        return 2
    index_dir, state_path = index_paths(args.data_dir, args.profile)
    if not state_path.exists():
        print(f"no index for profile {args.profile!r}; run `eka ingest` first", file=sys.stderr)
        return 2

    embedder = make_embedder(args.profile, args.data_dir)
    spec = IndexSpec(embedder.model_name, embedder.runtime, embedder.dim)
    local = QdrantLocalStore(index_dir)
    state = StateDb(state_path)
    remote = PineconeStore(
        key,
        index_name=config.indexes[args.profile],
        namespace=args.namespace,
        api_version=config.api_version,
        control_url=config.control_url,
        budget=RequestBudget(
            args.data_dir / "pinecone_budget.json", {"pinecone": config.requests_per_day}
        ),
        meta_path=args.data_dir / "pinecone_index.json",
    )
    try:
        local.ensure_index(spec)
        remote.ensure_index(spec)
        if args.pinecone_command == "push":
            n = push(local, remote)
            print(f"{n} vectors in {config.indexes[args.profile]}/{args.namespace}")
            return 0
        directory = load_directory(args.corpus / "principals.json")
        report = run_parity(
            local=DenseRetriever(embedder, local, state),
            remote=DenseRetriever(embedder, remote, state),
            cases=gold.select_split(gold.load_golden(args.golden), "dev"),
            directory=directory,
            oracle=AccessOracle(args.corpus / "manifest.jsonl", directory),
            limit=args.limit,
        )
        print(f"queries: {report.queries}")
        print(f"leaks: {report.leaks}; remote filter misses: {report.remote_filter_misses}")
        print(f"mismatches: {len(report.mismatches)}; reordered: {report.reordered}")
        print(f"stale hits: {report.stale}")
        for line in report.mismatches[:20]:
            print(f"  differs: {line}")
        print("PARITY PASS" if report.passed else "PARITY FAIL")
        return 0 if report.passed else 1
    except (VectorStoreError, EmbedderMismatchError) as exc:
        print(f"pinecone error: {exc}", file=sys.stderr)
        return 1
    finally:
        local.close()
        state.close()
