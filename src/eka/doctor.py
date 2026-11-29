"""``eka doctor``: checks that this machine can run the pipeline, before a long ingest fails.

It exists because native packages can be blocked by Windows Application Control (WinError 4551)
and because SQLite's FTS5 (needed for BM25 in Phase 3) is not guaranteed to be compiled in.
"""

from __future__ import annotations

import importlib
import platform
import shutil
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

OK, WARN, FAIL = "ok", "warn", "fail"

NATIVE_IMPORTS = (
    ("numpy", True),
    ("onnxruntime", True),
    ("tokenizers", True),
    ("fastembed", True),
    ("qdrant_client", True),
    ("pypdf", False),
    ("pydantic_core", False),
)
BLOCKED_HINTS = ("4551", "application control", "blocked", "dll load failed")


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str


def check_python() -> Check:
    v = sys.version_info
    ok = (v.major, v.minor) >= (3, 12)
    return Check(
        "python",
        OK if ok else FAIL,
        f"{platform.python_implementation()} {v.major}.{v.minor}.{v.micro}",
    )


def check_fts5() -> Check:
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE VIRTUAL TABLE t USING fts5(body)")
        conn.execute("INSERT INTO t VALUES ('annual leave policy')")
        hit = conn.execute("SELECT count(*) FROM t WHERE t MATCH 'leave'").fetchone()[0]
        bm25 = conn.execute("SELECT bm25(t) FROM t WHERE t MATCH 'leave'").fetchone()
        return Check(
            "sqlite_fts5",
            OK if hit == 1 and bm25 is not None else FAIL,
            f"SQLite {sqlite3.sqlite_version}, FTS5 and bm25() work",
        )
    except sqlite3.Error as exc:
        return Check(
            "sqlite_fts5", FAIL, f"SQLite {sqlite3.sqlite_version} has no usable FTS5: {exc}"
        )
    finally:
        conn.close()


def check_import(name: str, required: bool) -> Check:
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError:
        status = WARN if required else FAIL
        return Check(f"import {name}", status, "not installed (run: uv sync --all-extras)")
    except Exception as exc:  # noqa: BLE001  native load failures raise OSError/ImportError variants
        message = str(exc)
        if any(h in message.lower() for h in BLOCKED_HINTS):
            return Check(
                f"import {name}",
                FAIL,
                f"blocked by the operating system ({message[:120]}); see docs/windows-setup.md",
            )
        return Check(f"import {name}", FAIL, f"{type(exc).__name__}: {message[:160]}")
    return Check(f"import {name}", OK, str(getattr(module, "__version__", "")) or "imported")


def memory_gib() -> tuple[float, float] | None:
    """(total, available) in GiB, or None when the platform gives no cheap answer."""
    if sys.platform == "win32":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [  # noqa: RUF012
                ("length", ctypes.c_ulong),
                ("load", ctypes.c_ulong),
                ("total_phys", ctypes.c_ulonglong),
                ("avail_phys", ctypes.c_ulonglong),
                ("total_page", ctypes.c_ulonglong),
                ("avail_page", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("avail_virtual", ctypes.c_ulonglong),
                ("avail_ext", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(MemoryStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))  # type: ignore[attr-defined]
        return status.total_phys / 2**30, status.avail_phys / 2**30
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        values = {}
        for line in meminfo.read_text().splitlines():
            key, _, rest = line.partition(":")
            values[key] = int(rest.split()[0]) / 2**20
        return values.get("MemTotal", 0.0), values.get("MemAvailable", 0.0)
    return None


def check_memory() -> Check:
    mem = memory_gib()
    if mem is None:
        return Check("memory", WARN, "could not read memory on this platform")
    total, avail = mem
    status = OK if avail >= 2.0 else WARN
    return Check(
        "memory",
        status,
        f"{avail:.1f} GiB available of {total:.1f} GiB"
        + ("" if status == OK else "; close apps before ingesting"),
    )


def check_disk(data_dir: Path) -> Check:
    target = data_dir if data_dir.exists() else Path(".")
    free = shutil.disk_usage(target).free / 2**30
    return Check("disk", OK if free >= 5 else WARN, f"{free:.0f} GiB free near {target}")


def check_models(data_dir: Path) -> Check:
    cache = data_dir / "models"
    if not cache.exists():
        return Check(
            "model cache", WARN, f"{cache} is empty; the first ingest downloads the embedding model"
        )
    names = sorted(p.name for p in cache.iterdir() if p.is_dir())
    return Check("model cache", OK, f"{len(names)} cached model folder(s)")


def check_corpus(corpus_dir: Path) -> Check:
    from eka.corpus.generate import verify_corpus

    if not (corpus_dir / "manifest.jsonl").exists():
        return Check("corpus", WARN, f"no corpus at {corpus_dir} (run: eka corpus generate)")
    problems = verify_corpus(corpus_dir)
    if problems:
        return Check("corpus", FAIL, f"{len(problems)} problem(s), first: {problems[0]}")
    return Check("corpus", OK, f"{corpus_dir} matches its manifest")


def run_doctor(data_dir: Path, corpus_dir: Path) -> list[Check]:
    checks = [check_python(), check_fts5()]
    checks += [check_import(name, required) for name, required in NATIVE_IMPORTS]
    checks += [
        check_memory(),
        check_disk(data_dir),
        check_models(data_dir),
        check_corpus(corpus_dir),
    ]
    return checks
