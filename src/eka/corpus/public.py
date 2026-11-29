"""Download public PDFs listed in ``corpus/public/manifest.yaml`` for local use.

Files go to ``data/public/`` (git-ignored; nothing is redistributed). The first fetch pins each
file's SHA-256 in ``manifest.lock.json``; later fetches report any upstream change instead of
silently accepting it. A ``manifest.jsonl`` is written so the local-files connector can ingest the
folder with a public ACL.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

MAX_BYTES = 80 * 1024 * 1024
USER_AGENT = "enterprise-knowledge-assistant/0.1 (portfolio project; polite single-threaded fetch)"


Opener = Callable[[urllib.request.Request], Any]


@dataclass(frozen=True)
class FetchResult:
    slug: str
    status: str  # ok | cached | changed-upstream | error
    detail: str = ""


def load_manifest(path: Path) -> list[dict[str, Any]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    docs: list[dict[str, Any]] = data["documents"]
    slugs = [d["slug"] for d in docs]
    if len(slugs) != len(set(slugs)):
        raise ValueError("duplicate slug in public manifest")
    return docs


def _default_opener(request: urllib.request.Request) -> Any:
    return urllib.request.urlopen(request, timeout=60)  # noqa: S310  https URLs from our manifest


def fetch_all(
    manifest: Path,
    dest: Path,
    lock_path: Path,
    only: set[str] | None = None,
    delay: float = 1.0,
    opener: Opener = _default_opener,
    sleep: Callable[[float], None] = time.sleep,
) -> list[FetchResult]:
    docs = load_manifest(manifest)
    lock: dict[str, dict[str, Any]] = (
        json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.exists() else {}
    )
    dest.mkdir(parents=True, exist_ok=True)
    results: list[FetchResult] = []
    fetched_any = False
    for doc in docs:
        slug = doc["slug"]
        if only and slug not in only:
            continue
        target = dest / f"{slug}.pdf"
        if (
            target.exists()
            and slug in lock
            and hashlib.sha256(target.read_bytes()).hexdigest() == lock[slug]["sha256"]
        ):
            results.append(FetchResult(slug, "cached"))
            continue
        if fetched_any:
            sleep(delay)
        fetched_any = True
        try:
            request = urllib.request.Request(doc["url"], headers={"User-Agent": USER_AGENT})  # noqa: S310
            with opener(request) as response:
                data = response.read(MAX_BYTES + 1)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            results.append(FetchResult(slug, "error", str(exc)))
            continue
        if len(data) > MAX_BYTES:
            results.append(FetchResult(slug, "error", "file larger than the size limit"))
            continue
        if not data.startswith(b"%PDF"):
            results.append(FetchResult(slug, "error", "response is not a PDF"))
            continue
        digest = hashlib.sha256(data).hexdigest()
        if slug in lock and lock[slug]["sha256"] != digest:
            results.append(
                FetchResult(
                    slug,
                    "changed-upstream",
                    f"pinned {lock[slug]['sha256'][:12]}, got {digest[:12]}",
                )
            )
            continue
        target.write_bytes(data)
        lock[slug] = {"sha256": digest, "bytes": len(data), "url": doc["url"]}
        results.append(FetchResult(slug, "ok", f"{len(data) // 1024} KB"))
    lock_path.write_text(
        json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    write_local_manifest(docs, dest)
    return results


def write_local_manifest(docs: list[dict[str, Any]], dest: Path) -> None:
    now = datetime.now(UTC).isoformat()
    lines = []
    for doc in docs:
        if not (dest / f"{doc['slug']}.pdf").exists():
            continue
        entry: dict[str, Any] = {
            "path": f"{doc['slug']}.pdf",
            "title": doc["title"],
            "department": "security",
            "sensitivity": "public",
            "acl": ["*"],
            "last_modified": now,
        }
        for key in ("series_id", "version", "effective_date"):
            if doc.get(key):
                entry[key] = doc[key]
        lines.append(json.dumps(entry, sort_keys=True, ensure_ascii=False))
    (dest / "manifest.jsonl").write_text(
        "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8", newline="\n"
    )
