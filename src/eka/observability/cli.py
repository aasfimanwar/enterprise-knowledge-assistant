"""``eka audit verify | summary`` and ``eka loadtest``."""

from __future__ import annotations

import argparse
import collections
import json
import platform
import sys
import time
from collections.abc import Callable
from pathlib import Path

from eka.observability.audit import streams, verify


def add_observability_parsers(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
    add_common: Callable[[argparse.ArgumentParser], None],
) -> None:
    audit = sub.add_parser("audit", help="check and summarise the audit trail")
    cmds = audit.add_subparsers(dest="audit_command", required=True)
    for name, text in (
        ("verify", "check that no record was changed, lost or reordered"),
        ("summary", "outcomes, cache use, tokens and estimated cost from the audit trail"),
    ):
        p = cmds.add_parser(name, help=text)
        p.add_argument("--dir", type=Path, default=Path("data/audit"))
        if name == "verify":
            p.add_argument("--stream", default=None, help="one writer's stream, such as api")
            p.add_argument("--expect-head", default=None, help="the head hash you saved earlier")
            p.add_argument("--require-genesis", action="store_true")
        else:
            p.add_argument("--since", default=None, help="only days from YYYY-MM-DD")

    auth = sub.add_parser("auth", help="owner-signed demo tokens (no identity provider needed)")
    acmds = auth.add_subparsers(dest="auth_command", required=True)
    keygen = acmds.add_parser("keygen", help="make a signing key and its public key set")
    keygen.add_argument("--out", type=Path, default=Path("secrets"))
    mint = acmds.add_parser("mint", help="sign a short-lived token for one directory user")
    mint.add_argument("--user", required=True)
    mint.add_argument("--hours", type=float, default=24.0)
    mint.add_argument("--issuer", required=True, help="the value the server has as EKA_OIDC_ISSUER")
    mint.add_argument("--audience", default="eka-api")
    mint.add_argument("--keys", type=Path, default=Path("secrets"))
    mint.add_argument("--corpus", type=Path, default=Path("corpus/synthetic"))

    load = sub.add_parser("loadtest", help="measure the query service (manual)")
    load.add_argument("--url", default="http://127.0.0.1:8000")
    load.add_argument("--corpus", type=Path, default=Path("corpus/synthetic"))
    load.add_argument("--golden", type=Path, default=Path("evals/golden_v2.jsonl"))
    load.add_argument("--concurrency", type=int, default=2)
    load.add_argument("--requests", type=int, default=100)
    load.add_argument("--out", type=Path, default=None)
    load.add_argument("--note", default="", help="profile, machine and model, for the record")


def cmd_audit(args: argparse.Namespace) -> int:
    if not args.dir.is_dir():
        print(f"no audit directory at {args.dir}", file=sys.stderr)
        return 2
    if args.audit_command == "verify":
        result = verify(
            args.dir,
            expect_head=args.expect_head,
            require_genesis=args.require_genesis,
            stream=args.stream,
        )
        print(f"{result.records} records in {result.files} files, streams: {sorted(result.heads)}")
        for name, head in sorted(result.heads.items()):
            print(f"  head[{name}] = {head}")
        for note in result.notes:
            print(f"  note: {note}")
        for problem in result.problems:
            print(f"  PROBLEM: {problem}")
        print("AUDIT OK" if result.ok else "AUDIT FAILED")
        return 0 if result.ok else 1
    return _summary(args)


def _summary(args: argparse.Namespace) -> int:
    outcomes: collections.Counter[str] = collections.Counter()
    per_model: dict[str, dict[str, float]] = collections.defaultdict(
        lambda: {"calls": 0, "input": 0, "output": 0, "cost_usd": 0.0}
    )
    kinds: collections.Counter[str] = collections.Counter()
    caches: collections.Counter[str] = collections.Counter()
    for name in streams(args.dir):
        for path in sorted(args.dir.glob(f"audit-{name}-*.jsonl")):
            day = path.stem.removeprefix(f"audit-{name}-")
            if args.since and day < args.since:
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    event = json.loads(line)["event"]
                except (ValueError, KeyError):
                    continue
                kinds[str(event.get("event"))] += 1
                if event.get("event") != "query":
                    continue
                outcomes[str(event.get("outcome"))] += 1
                caches[str(event.get("cache") or "none")] += 1
                if event.get("generator_called") and event.get("model"):
                    row = per_model[str(event["model"])]
                    row["calls"] += 1
                    row["input"] += event.get("input_tokens") or 0
                    row["output"] += event.get("output_tokens") or 0
                    row["cost_usd"] += event.get("shadow_cost_usd") or 0.0
    print("events:", dict(kinds))
    print("query outcomes:", dict(outcomes))
    print("answer cache:", dict(caches))
    for model, row in sorted(per_model.items()):
        print(
            f"{model}: {int(row['calls'])} calls, {int(row['input'])} in, {int(row['output'])} out,"
            f" estimated list-price cost ${row['cost_usd']:.4f} (streamed answers report no tokens)"
        )
    return 0


def cmd_loadtest(args: argparse.Namespace) -> int:
    from eka.evals import golden as gold
    from eka.observability.loadtest import http_send, mint_token, run_load
    from eka.principals import load_directory

    directory = load_directory(args.corpus / "principals.json")
    cases = [c for c in gold.select_split(gold.load_golden(args.golden), "dev") if c.question]
    users = sorted({c.ask_as for c in cases if c.ask_as in directory.users})
    try:
        tokens = {u: mint_token(args.url, u) for u in users}
    except OSError as exc:
        print(f"cannot reach {args.url} or its dev issuer: {exc}", file=sys.stderr)
        return 1
    work = [(tokens[c.ask_as], c.question) for c in cases if c.ask_as in tokens]
    result = run_load(http_send(args.url), work, concurrency=args.concurrency, total=args.requests)
    report = {
        "when": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "url": args.url,
        "concurrency": args.concurrency,
        "distinct_questions": len(work),
        "users": len(tokens),
        "machine": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "note": args.note,
        **result.summary(),
    }
    print(json.dumps(report, indent=2))
    out = args.out or Path("data/loadtests") / f"loadtest-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


def cmd_auth(args: argparse.Namespace) -> int:
    from eka.auth.offline_issuer import JWKS_NAME, PRIVATE_NAME, generate_keypair, mint
    from eka.principals import load_directory

    if args.auth_command == "keygen":
        try:
            private, jwks = generate_keypair(args.out)
        except FileExistsError as exc:
            print(exc, file=sys.stderr)
            return 1
        print(f"private key (keep it off the server, never commit it): {private}")
        print(f"public key set (put this on the server):               {jwks}")
        return 0
    directory = load_directory(args.corpus / "principals.json")
    try:
        token = mint(
            args.keys / PRIVATE_NAME,
            args.keys / JWKS_NAME,
            issuer=args.issuer,
            audience=args.audience,
            directory=directory,
            user_id=args.user,
            ttl_s=int(args.hours * 3600),
        )
    except KeyError:
        print(f"{args.user!r} is not in the directory: {sorted(directory.users)}", file=sys.stderr)
        return 1
    except (ValueError, OSError) as exc:
        print(f"cannot mint a token: {exc}", file=sys.stderr)
        return 1
    print(token)
    print(f"valid for {args.hours:g} hours, as {args.user}", file=sys.stderr)
    return 0
