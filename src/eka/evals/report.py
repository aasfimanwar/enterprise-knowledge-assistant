"""Text for the console and the RESULTS.md entries. Only real runs produce entries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

CALIBRATION_FILE = Path("evals/judge_calibration.json")
MIN_CASES_NOTE = 10


def _ci(entry: dict[str, Any]) -> str:
    if entry["mean"] is None:
        return "n/a"
    return f"{entry['mean']:.3f} [{entry['lo']:.3f}, {entry['hi']:.3f}] (n={entry['n']})"


def _lat(block: dict[str, float | None]) -> str:
    def f(v: float | None) -> str:
        return "n/a" if v is None else f"{v:.1f}"

    return f"{f(block['p50'])} / {f(block['p95'])} / {f(block['p99'])} ms"


def _config_summary(system: dict[str, Any]) -> str:
    keys = ("retriever", "embedder", "reranker", "candidate_pool", "rrf_k", "collapse_duplicates")
    return ", ".join(f"{k}={system[k]}" for k in keys if k in system)


def judge_calibration_status(run: dict[str, Any], path: Path = CALIBRATION_FILE) -> str:
    if not path.exists():
        return "NOT calibrated: no human comparison yet, so judge metrics are unvalidated."
    data = json.loads(path.read_text(encoding="utf-8"))
    system = run["system"]
    if (
        data.get("judge_model") != system["judge"]["model"]
        or data.get("judge_prompt") != system["judge_prompt"]
    ):
        return "NOT calibrated for this judge model and prompt version (calibration is stale)."
    c = data["correct"]
    return (
        f"calibrated on {c['n']} human-graded answers: agreement {c['agreement']:.2f}, "
        f"kappa {c['kappa'] if c['kappa'] is None else round(c['kappa'], 2)}"
    )


def format_entry(run: dict[str, Any]) -> str:
    """A RESULTS.md entry in the template's shape."""
    lines = [
        f"### {run['run_id']} ({run['created'][:10]})",
        f"- Git SHA: {run['git_sha']}",
        f"- Profile: {run['profile'].upper()}",
        f"- Config hash: {run['config_hash']} ({_config_summary(run['system'])})",
        f"- Dataset: {run['golden']['version']}, split {run['golden']['split']} "
        f"({run['golden']['cases']} cases)",
    ]
    if run["kind"] == "retrieval":
        m = run["metrics"]
        lines.append(
            "- Retrieval: "
            + ", ".join(f"{n} {_ci(m[n])}" for n in m if n.startswith(("recall", "mrr", "ndcg")))
        )
        if "distractor@5" in m:
            lines.append(f"- Stale or conflicting document in top 5: {_ci(m['distractor@5'])}")
        lk = run["leaks"]
        lines.append(
            f"- Access leaks: {lk['cases_with_leak']} cases, {lk['chunks']} chunks, "
            f"{lk['sweep_leaks']} in {lk['sweep_queries']} deny-sweep queries "
            f"(ACL re-check dropped {lk['acl_dropped']})"
        )
        lat = run["latency_ms"]
        stages = "; ".join(f"{name} {_lat(lat[name])}" for name in lat if name != "total")
        lines.append(
            f"- Latency p50 / p95 / p99: total {_lat(lat['total'])}"
            + (f" ({stages})" if stages else "")
        )
        if run.get("duplicates_collapsed"):
            collapsed = run["duplicates_collapsed"]
            lines.append(f"- Duplicate chunks collapsed after access filtering: {collapsed}")
    else:
        m = run["metrics"]
        names = (
            "faithful",
            "relevant",
            "answer_correct",
            "citation_precision",
            "has_citation",
            "value_match",
            "correct_refusal",
            "over_refusal",
        )
        lines.append("- Generation: " + ", ".join(f"{n} {_ci(m[n])}" for n in names if n in m))
        lines.append(f"- Judge: {judge_calibration_status(run)}")
        lines.append(
            f"- Tokens (shadow cost not priced yet): {run['tokens']['input']} in, "
            f"{run['tokens']['output']} out; judge parse failures: {run['judge_errors']}"
        )
    peak = run["peak_memory_mib"]
    lines.append(f"- Peak memory: {'unavailable' if peak is None else f'{peak:.0f} MiB'}")
    small = [s for s, v in run["by_stratum"].items() if v["cases"] < MIN_CASES_NOTE]
    lines.append(
        "- Notes: dev split only; intervals are bootstrap 95%. Strata with fewer than "
        f"{MIN_CASES_NOTE} cases ({', '.join(small) or 'none'}) are too small to claim differences."
    )
    return "\n".join(lines) + "\n"


def append_to_results(results: Path, run: dict[str, Any]) -> None:
    if not run["reportable"]:
        raise ValueError("this run used a test stand-in embedder and may not enter RESULTS.md")
    header = f"## {run['profile'].upper()} runs"
    text = results.read_text(encoding="utf-8")
    start = text.index(header)
    body_start = start + len(header)
    nxt = text.find("\n## ", body_start)
    end = len(text) if nxt < 0 else nxt
    section = text[body_start:end].replace("\nNo runs yet.\n", "\n").rstrip("\n")
    section += "\n\n" + format_entry(run)
    results.write_text(text[:body_start] + section + "\n" + text[end:], encoding="utf-8")
