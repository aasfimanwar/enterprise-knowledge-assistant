"""A tamper-evident audit trail: append-only JSON lines, each one carrying the hash of the last.

Changing, deleting or reordering any record except the very last ones breaks the chain from that
point on, and ``verify`` says where. Cutting records off the end cannot be seen from the files
alone, so ``verify`` prints the head hash: keep a copy somewhere the service cannot write and pass
it back as ``expect_head`` later.

Each writer (the API, the command line) keeps its own stream of files and its own chain, because
two processes appending to one chain would corrupt it. Events never hold question text, answers,
tokens or headers. See ADR-027.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

GENESIS = "0" * 64
SUFFIX = ".jsonl"
_NAME = re.compile(r"^audit-(?P<stream>[a-z0-9]+)-\d{4}-\d{2}-\d{2}\.jsonl$")
DEFAULT_STREAM = "api"


def _now() -> datetime:
    return datetime.now(UTC)


def _hash(line: str) -> str:
    return hashlib.sha256(line.encode("utf-8")).hexdigest()


def _files(directory: Path, stream: str) -> list[Path]:
    return sorted(directory.glob(f"audit-{stream}-*{SUFFIX}"))


def streams(directory: Path) -> list[str]:
    found = {m["stream"] for f in directory.glob(f"audit-*{SUFFIX}") if (m := _NAME.match(f.name))}
    return sorted(found)


def _last_record(path: Path) -> tuple[int, str] | None:
    """(seq, hash of the line) of the last complete line in a file, or None if it has none."""
    lines = [ln for ln in path.read_text(encoding="utf-8").split("\n") if ln.strip()]
    if not lines:
        return None
    try:
        return int(json.loads(lines[-1])["seq"]), _hash(lines[-1])
    except (ValueError, KeyError, TypeError):
        return 0, _hash(lines[-1])  # a damaged last line: carry on, and let verify report it


class AuditLog:
    def __init__(
        self,
        directory: Path,
        *,
        clock: Callable[[], datetime] = _now,
        fsync: bool = True,
        stream: str = DEFAULT_STREAM,
    ) -> None:
        if not re.fullmatch(r"[a-z0-9]+", stream):
            raise ValueError("a stream name is lowercase letters and digits")
        self.directory = directory
        self.stream = stream
        self._clock = clock
        self._fsync = fsync
        self._lock = threading.Lock()
        directory.mkdir(parents=True, exist_ok=True)
        self._seq = 0
        self._head = GENESIS
        for path in reversed(_files(directory, stream)):
            last = _last_record(path)
            if last is not None:
                self._seq, self._head = last
                break

    @property
    def head(self) -> str:
        return self._head

    def write(self, event: dict[str, Any]) -> None:
        """Append one record. Raises ``OSError`` if it cannot be written; callers must count it."""
        with self._lock:
            now = self._clock()
            record = {
                "seq": self._seq + 1,
                "ts": now.isoformat(timespec="milliseconds"),
                "prev": self._head,
                "event": event,
            }
            line = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            path = self.directory / f"audit-{self.stream}-{now:%Y-%m-%d}{SUFFIX}"
            torn = path.exists() and path.stat().st_size > 0 and not _ends_with_newline(path)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(("\n" if torn else "") + line + "\n")
                handle.flush()
                if self._fsync:
                    os.fsync(handle.fileno())
            self._seq += 1
            self._head = _hash(line)

    def healthy(self) -> bool:
        """Whether a record could be written right now (checked without writing one)."""
        return self.directory.is_dir() and os.access(self.directory, os.W_OK)


def _ends_with_newline(path: Path) -> bool:
    with path.open("rb") as handle:
        handle.seek(-1, os.SEEK_END)
        return handle.read(1) == b"\n"


@dataclass
class VerifyResult:
    files: int = 0
    records: int = 0
    #: The last record's hash for each stream. Keep a copy somewhere the service cannot write.
    heads: dict[str, str] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def head(self) -> str:
        """The head of the only stream, or the genesis value if there is not exactly one."""
        return next(iter(self.heads.values())) if len(self.heads) == 1 else GENESIS


def _verify_stream(
    directory: Path, stream: str, result: VerifyResult, require_genesis: bool
) -> str:
    running: str | None = None
    seq = 0
    for path in _files(directory, stream):
        result.files += 1
        for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
            if not line.strip():
                continue
            where = f"{path.name}:{number}"
            try:
                record = json.loads(line)
                rec_seq, prev, event = int(record["seq"]), str(record["prev"]), record["event"]
                if not isinstance(event, dict):
                    raise TypeError("event is not an object")
            except (ValueError, KeyError, TypeError) as exc:
                result.problems.append(f"{where}: unreadable record ({exc})")
                running = _hash(line)
                continue
            if running is None:
                if prev != GENESIS:
                    note = f"{where}: the first record does not start at the beginning of the log"
                    (result.problems if require_genesis else result.notes).append(
                        note + " (older files removed?)"
                    )
                seq = rec_seq - 1
            else:
                if prev != running:
                    result.problems.append(f"{where}: chain broken (a record was changed or lost)")
                if rec_seq != seq + 1:
                    result.problems.append(f"{where}: sequence jumps from {seq} to {rec_seq}")
            seq = rec_seq
            running = _hash(line)
            result.records += 1
    return running or GENESIS


def verify(
    directory: Path,
    expect_head: str | None = None,
    require_genesis: bool = False,
    stream: str | None = None,
) -> VerifyResult:
    """Check every stream (or one). ``expect_head`` needs a single stream to compare against."""
    result = VerifyResult()
    for name in [stream] if stream else streams(directory):
        result.heads[name] = _verify_stream(directory, name, result, require_genesis)
    if expect_head is not None:
        if len(result.heads) != 1:
            result.problems.append("expect_head needs exactly one stream; pass stream=")
        elif result.head != expect_head:
            result.problems.append("the log's last record is not the one you expected (cut short?)")
    return result
