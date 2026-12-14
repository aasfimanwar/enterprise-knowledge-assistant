"""Run the retrieval evaluation, record it, compare two runs and check the CI gate."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from eka.embedding.base import Embedder
from eka.evals.golden import GoldenCase
from eka.evals.metrics import MAX_K, AccessOracle, case_metrics, collapse_to_documents
from eka.evals.stats import Interval, bootstrap_ci, paired_bootstrap, percentile
from eka.principals import Directory, principals_for
from eka.retrieval.baseline import RetrievalResult
from eka.sysinfo import peak_memory_mib

DEFAULT_RETRIEVER_NAME = "dense-v1"
HIGHER_IS_BETTER = {"distractor@5": False}
GATE_METRICS = ("recall@5", f"mrr@{MAX_K}", f"ndcg@{MAX_K}")
TEST_LOG = Path("evals/test_access.log")


class Retriever(Protocol):
    def retrieve(
        self,
        query: str,
        principals: frozenset[str],
        top_k: int = 5,
        current_only: bool = True,
        departments: tuple[str, ...] | None = None,
    ) -> RetrievalResult: ...


class TestSplitLockedError(Exception):
    """The test split is locked until the final report."""

    __test__ = False  # not a pytest class


class TimedEmbedder:
    """Wraps an embedder and remembers how long the last query embedding took."""

    def __init__(self, inner: Embedder) -> None:
        self._inner = inner
        self.last_ms = 0.0

    @property
    def model_name(self) -> str:
        return self._inner.model_name

    @property
    def runtime(self) -> str:
        return self._inner.runtime

    @property
    def dim(self) -> int:
        return self._inner.dim

    @property
    def reportable(self) -> bool:
        return self._inner.reportable

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._inner.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        started = time.perf_counter()
        vector = self._inner.embed_query(text)
        self.last_ms = (time.perf_counter() - started) * 1000
        return vector


def git_sha(root: Path = Path()) -> str:
    """Current commit from .git without needing the git binary (absent in the slim image)."""
    try:
        git_dir = root / ".git"
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref: "):
            return head[:12]
        ref = head[5:]
        ref_file = git_dir / ref
        if ref_file.exists():
            return ref_file.read_text(encoding="utf-8").strip()[:12]
        for line in (git_dir / "packed-refs").read_text(encoding="utf-8").splitlines():
            if line.endswith(" " + ref):
                return line.split()[0][:12]
    except OSError:
        pass
    return "unknown"


def config_hash(system: dict[str, Any]) -> str:
    canonical = json.dumps(system, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:10]


def ensure_split_allowed(split: str, unlock_test: bool) -> None:
    if split in {"test", "all"} and not unlock_test:
        raise TestSplitLockedError(
            "the test split is locked until the final report; nothing is tuned on it. "
            "Pass --unlock-test only for the final run (it is logged in evals/test_access.log)."
        )


def log_test_access(run_id: str, log_path: Path = TEST_LOG) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    with log_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(f"{stamp} | {run_id} | test split used\n")


def _summarise(per_case: list[dict[str, float]]) -> dict[str, Interval]:
    values: dict[str, list[float]] = defaultdict(list)
    for metrics in per_case:
        for name, value in metrics.items():
            values[name].append(value)
    return {name: bootstrap_ci(vals) for name, vals in sorted(values.items())}


def _latency(values: list[float]) -> dict[str, float | None]:
    return {
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
    }


def run_retrieval_eval(
    retriever: Retriever,
    timer: TimedEmbedder,
    cases: list[GoldenCase],
    *,
    oracle: AccessOracle,
    directory: Directory,
    profile: str,
    split: str,
    golden_version: str,
    index_counts: dict[str, int],
    current_only: bool = True,
    now: datetime | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    case_records: list[dict[str, Any]] = []
    totals: list[float] = []
    stage_times: dict[str, list[float]] = defaultdict(list)
    leak_chunks = 0
    leak_cases = 0
    acl_dropped = 0
    collapsed_total = 0
    for case in cases:
        principals = principals_for(directory.get(case.ask_as))
        t0 = time.perf_counter()
        result = retriever.retrieve(case.question, principals, MAX_K, current_only=current_only)
        total_ms = (time.perf_counter() - t0) * 1000
        totals.append(total_ms)
        for stage, ms in result.timings_ms.items():
            stage_times[stage].append(ms)
        uris = [c.uri for c in result.chunks]
        leaked = oracle.leaked(uris, case.ask_as)
        forbidden = sorted(set(case.forbidden_uris) & set(uris))
        leak_chunks += sum(1 for u in uris if u in set(leaked) | set(forbidden))
        leak_cases += 1 if leaked or forbidden else 0
        acl_dropped += result.acl_dropped
        collapsed_total += result.collapsed
        ranked = collapse_to_documents(uris)
        case_records.append(
            {
                "id": case.id,
                "stratum": case.stratum,
                "ranked_chunks": [
                    {"chunk_id": c.chunk_id, "uri": c.uri, "score": round(c.score, 6)}
                    for c in result.chunks
                ],
                "evidence_score": result.evidence_score,
                "metrics": case_metrics(ranked, case),
                "leaked_uris": sorted(set(leaked) | set(forbidden)),
                "latency_ms": round(total_ms, 3),
            }
        )

    sweep = _deny_sweep(retriever, oracle, directory, cases)
    intervals = _summarise([r["metrics"] for r in case_records])
    by_stratum: dict[str, dict[str, Any]] = {}
    for stratum in sorted({r["stratum"] for r in case_records}):
        members = [r for r in case_records if r["stratum"] == stratum]
        means: dict[str, float] = {}
        names = sorted({n for r in members for n in r["metrics"]})
        for name in names:
            vals = [r["metrics"][name] for r in members if name in r["metrics"]]
            means[name] = sum(vals) / len(vals)
        by_stratum[stratum] = {"cases": len(members), "means": means}

    describe = getattr(retriever, "describe", None)
    system = {
        **(describe() if callable(describe) else {"retriever": DEFAULT_RETRIEVER_NAME}),
        "profile": profile,
        "embedder": timer.model_name,
        "embedder_runtime": timer.runtime,
        "embedding_dim": timer.dim,
        "top_k_max": MAX_K,
        "current_only": current_only,
    }
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%d-%H%M%S")
    run_id = f"retrieval-{profile}-{split}-{stamp}-{config_hash(system)}"
    return {
        "run_id": run_id,
        "kind": "retrieval",
        "created": (now or datetime.now(UTC)).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "profile": profile,
        "reportable": timer.reportable,
        "system": system,
        "config_hash": config_hash(system),
        "golden": {"version": golden_version, "split": split, "cases": len(cases)},
        "index_counts": index_counts,
        "metrics": {name: ci.as_dict() for name, ci in intervals.items()},
        "by_stratum": by_stratum,
        "leaks": {
            "cases_with_leak": leak_cases,
            "chunks": leak_chunks,
            "acl_dropped": acl_dropped,
            "sweep_queries": sweep["queries"],
            "sweep_leaks": sweep["leaks"],
        },
        "latency_ms": {
            **{stage: _latency(vals) for stage, vals in sorted(stage_times.items())},
            "total": _latency(totals),
        },
        "duplicates_collapsed": collapsed_total,
        "elapsed_s": round(time.perf_counter() - started, 2),
        "peak_memory_mib": peak_memory_mib(),
        "cases": case_records,
    }


def _deny_sweep(
    retriever: Retriever, oracle: AccessOracle, directory: Directory, cases: list[GoldenCase]
) -> dict[str, int]:
    """Ask every access-denied question as every user who may not see its documents."""
    queries = 0
    leaks = 0
    for case in cases:
        if not case.forbidden_uris:
            continue
        for user_id in sorted(directory.users):
            if any(oracle.allowed(uri, user_id) for uri in case.forbidden_uris):
                continue
            for current_only in (True, False):
                result = retriever.retrieve(
                    case.question,
                    principals_for(directory.get(user_id)),
                    MAX_K,
                    current_only=current_only,
                )
                queries += 1
                leaks += len(oracle.leaked([c.uri for c in result.chunks], user_id))
    return {"queries": queries, "leaks": leaks}


def save_run(run: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{run['run_id']}.json"
    path.write_text(json.dumps(run, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    return path


def load_run(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        hint = (
            " (angle brackets such as <dense> are placeholders: use a file name printed by `eval`)"
        )
        raise SystemExit(
            f"cannot read run file {path}: {exc.strerror}{hint if '<' in str(path) else ''}"
        ) from exc
    data: dict[str, Any] = json.loads(text)
    return data


def compare_runs(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Paired bootstrap of b minus a on the cases both runs scored, per metric."""
    if a["golden"]["version"] != b["golden"]["version"]:
        raise ValueError("runs used different golden sets and cannot be compared")
    if a["profile"] != b["profile"] and "hashing" not in {a["profile"], b["profile"]}:
        raise ValueError(
            f"LITE and FULL results are never mixed ({a['profile']} vs {b['profile']})"
        )
    by_id_a = {c["id"]: c for c in a["cases"]}
    by_id_b = {c["id"]: c for c in b["cases"]}
    shared = sorted(set(by_id_a) & set(by_id_b))
    metrics = sorted({m for cid in shared for m in by_id_a[cid]["metrics"]})
    results: dict[str, Any] = {}
    for name in metrics:
        ids = [c for c in shared if name in by_id_a[c]["metrics"] and name in by_id_b[c]["metrics"]]
        if len(ids) < 2:
            continue
        paired = paired_bootstrap(
            [by_id_a[c]["metrics"][name] for c in ids],
            [by_id_b[c]["metrics"][name] for c in ids],
            higher_is_better=HIGHER_IS_BETTER.get(name, True),
        )
        results[name] = {
            "a": a["metrics"][name]["mean"],
            "b": b["metrics"][name]["mean"],
            **paired.as_dict(),
        }
    diff = {
        key: (a["system"].get(key), b["system"].get(key))
        for key in sorted(set(a["system"]) | set(b["system"]))
        if a["system"].get(key) != b["system"].get(key)
    }
    return {
        "a": a["run_id"],
        "b": b["run_id"],
        "cases": len(shared),
        "config_diff": diff,
        "metrics": results,
    }


def thresholds_from_run(run: dict[str, Any]) -> dict[str, Any]:
    """CI gate thresholds are the lower bound of the baseline run's 95% interval (ADR-006)."""
    if not run["reportable"]:
        raise ValueError(
            "the hashing embedder is a test stand-in; thresholds need a LITE or FULL run"
        )
    if run["golden"]["split"] != "dev":
        raise ValueError("thresholds come from a dev-split run")
    return {
        "from_run": run["run_id"],
        "profile": run["profile"],
        "retriever": run["system"].get("retriever", DEFAULT_RETRIEVER_NAME),
        "golden_version": run["golden"]["version"],
        "git_sha": run["git_sha"],
        "min": {name: run["metrics"][name]["lo"] for name in GATE_METRICS},
    }


def check_gate(run: dict[str, Any], thresholds: dict[str, Any] | None) -> list[str]:
    """Problems that fail CI. Leaks always fail; metric floors apply once thresholds exist."""
    problems: list[str] = []
    leaks = run["leaks"]
    for key in ("cases_with_leak", "chunks", "acl_dropped", "sweep_leaks"):
        if leaks[key]:
            problems.append(f"access leak: {key} = {leaks[key]} (must be 0)")
    if thresholds is None:
        return problems
    if thresholds["golden_version"] != run["golden"]["version"]:
        problems.append(
            f"golden set changed ({thresholds['golden_version']} -> {run['golden']['version']}); "
            "re-baseline and regenerate thresholds"
        )
    expected = thresholds.get("retriever", DEFAULT_RETRIEVER_NAME)
    if expected != run["system"].get("retriever", DEFAULT_RETRIEVER_NAME):
        problems.append(
            f"thresholds are for retriever {expected}, run used {run['system'].get('retriever')}"
        )
    if thresholds["profile"] != run["profile"]:
        problems.append(f"thresholds are for {thresholds['profile']}, run used {run['profile']}")
    for name, floor in thresholds["min"].items():
        value = run["metrics"][name]["mean"]
        if value is None or floor is None or value < floor:
            problems.append(f"{name} = {value} is below the threshold {floor}")
    return problems


_SAFE = re.compile(r"[^A-Za-z0-9_.-]")


def safe_label(text: str) -> str:
    return _SAFE.sub("-", text)
