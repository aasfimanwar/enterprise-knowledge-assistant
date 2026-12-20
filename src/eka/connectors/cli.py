"""``eka connectors list | seed-s3 | graph-mock``: look at a source before you index it."""

from __future__ import annotations

import argparse
import collections
import sys
from collections.abc import Callable
from pathlib import Path

from eka.config import Settings
from eka.connectors.base import ConnectorError
from eka.connectors.config import build_connector, load_connectors_config

KINDS = ("sharepoint", "s3", "sftp", "smb")


def add_connectors_parser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
    add_flags: Callable[[argparse.ArgumentParser], None],
) -> None:
    con = sub.add_parser("connectors", help="check and seed the document sources")
    commands = con.add_subparsers(dest="connectors_command", required=True)

    ls = commands.add_parser("list", help="list what a source would index, without indexing it")
    ls.add_argument("--from", dest="origin", choices=KINDS, required=True)
    ls.add_argument("--limit", type=int, default=8, help="how many documents to show")
    add_flags(ls)

    seed = commands.add_parser("seed-s3", help="upload a corpus folder to the S3 test store")
    seed.add_argument("--corpus", type=Path, default=Path("corpus/synthetic"))

    mock = commands.add_parser("graph-mock", help="run the test stand-in for Microsoft Graph")
    mock.add_argument("--corpus", type=Path, default=Path("corpus/synthetic"))
    mock.add_argument("--host", default="127.0.0.1")
    mock.add_argument("--port", type=int, default=8081)
    mock.add_argument(
        "--print-principal-map", action="store_true", help="print the principal map and exit"
    )


def add_source_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source-name", default=None, help="the name that prefixes document ids")
    parser.add_argument(
        "--accept-new-host-key",
        action="store_true",
        help="sftp: trust and record the server's key if it is not known yet",
    )


def cmd_connectors(args: argparse.Namespace) -> int:
    try:
        if args.connectors_command == "graph-mock":
            return _graph_mock(args)
        if args.connectors_command == "seed-s3":
            return _seed_s3(args)
        return _list(args)
    except ConnectorError as exc:
        print(f"connector error: {exc}", file=sys.stderr)
        return 1


def _list(args: argparse.Namespace) -> int:
    connector = build_connector(
        args.origin,
        Settings(),
        load_connectors_config(),
        source=args.source_name,
        accept_new_host_key=args.accept_new_host_key,
    )
    try:
        items = list(connector.list_items())
    finally:
        close = getattr(getattr(connector, "fs", None), "close", None)
        if close is not None:
            close()
    print(f"{len(items)} documents from {args.origin}")
    by_acl = collections.Counter(",".join(sorted(i.acl)) for i in items)
    for acl, count in by_acl.most_common():
        print(f"  {count:4d}  readable by {acl}")
    for item in items[: args.limit]:
        print(f"  {item.sensitivity:12s} {item.department:12s} {item.uri}")
    return 0


def _seed_s3(args: argparse.Namespace) -> int:
    from eka.connectors.manifest import MANIFEST_NAME, parse_manifest
    from eka.connectors.s3 import S3Client

    config = load_connectors_config()
    if config.s3 is None:
        raise ConnectorError("config/connectors.yaml has no s3 section")
    settings = Settings()
    if settings.s3_access_key is None or settings.s3_secret_key is None:
        raise ConnectorError("EKA_S3_ACCESS_KEY and EKA_S3_SECRET_KEY must be set")
    client = S3Client(
        config.s3.endpoint,
        config.s3.bucket,
        settings.s3_access_key.get_secret_value(),
        settings.s3_secret_key,
        region=config.s3.region,
        allow_http=config.s3.insecure_http,
    )
    client.ensure_bucket()
    manifest = args.corpus / MANIFEST_NAME
    prefix = config.s3.prefix.strip("/")
    prefix = prefix + "/" if prefix else ""
    paths = [MANIFEST_NAME] + [i.uri for i in parse_manifest(manifest.read_text("utf-8"), "seed")]
    for path in paths:
        client.put(prefix + path, (args.corpus / path).read_bytes())
    print(f"uploaded {len(paths)} files to {config.s3.endpoint}/{config.s3.bucket}")
    return 0


def _graph_mock(args: argparse.Namespace) -> int:
    from eka.connectors.graph_mock import MockGraph, principal_map_yaml, serve

    mock = MockGraph(args.corpus)
    if args.print_principal_map:
        print(principal_map_yaml(mock.items), end="")
        return 0
    print(f"mock Graph for {len(mock.items)} documents on http://{args.host}:{args.port}")
    serve(mock, args.host, args.port)
    return 0
