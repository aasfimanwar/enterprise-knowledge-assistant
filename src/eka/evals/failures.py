"""Which cases does a metric fail on, and do the same cases defeat every configuration?"""

from __future__ import annotations

from typing import Any

from eka.evals.golden import GoldenCase

LOWER_IS_BETTER = ("distractor",)


def _fails(metric: str, value: float) -> bool:
    return value > 0 if metric.startswith(LOWER_IS_BETTER) else value < 1


def failing_ids(runs: list[dict[str, Any]], metric: str, require_all: bool = True) -> list[str]:
    """Case ids where ``metric`` fails in every run (or in any run). Cases a run did not score
    for this metric are ignored for that run."""
    per_run: list[set[str]] = []
    scored: list[set[str]] = []
    for run in runs:
        failing: set[str] = set()
        seen: set[str] = set()
        for case in run["cases"]:
            if metric in case["metrics"]:
                seen.add(case["id"])
                if _fails(metric, case["metrics"][metric]):
                    failing.add(case["id"])
        per_run.append(failing)
        scored.append(seen)
    if not per_run:
        return []
    combined = set.union(*per_run) if not require_all else set.intersection(*per_run)
    return sorted(combined)


def format_failures(
    runs: list[dict[str, Any]],
    ids: list[str],
    golden: dict[str, GoldenCase],
    metric: str,
    require_all: bool = True,
) -> str:
    scope = "any of" if not require_all else "every one of"
    lines = [f"{len(ids)} case(s) fail {metric} in {scope} {len(runs)} run(s)"]
    by_run = [{c["id"]: c for c in run["cases"]} for run in runs]
    for cid in ids:
        case = golden.get(cid)
        lines.append("")
        lines.append(f"{cid}  [{case.stratum if case else '?'}]")
        if case:
            lines.append(f"  question: {case.question}")
            lines.append(f"  evidence: {', '.join(case.relevant_uris) or '(none)'}")
            if case.distractor_uris:
                lines.append(f"  wrong or outdated: {', '.join(case.distractor_uris)}")
        for run, cases in zip(runs, by_run, strict=True):
            rec = cases.get(cid)
            if rec is None:
                continue
            label = _label(run)
            if run.get("kind") == "generation":
                lines += _generation_lines(label, rec, case, metric)
                continue
            top = []
            for chunk in rec["ranked_chunks"]:
                if chunk["uri"] not in top:
                    top.append(chunk["uri"])
                if len(top) == 3:
                    break
            lines.append(f"  {label}: {metric}={rec['metrics'].get(metric)}  top: {'; '.join(top)}")
    return "\n".join(lines)


def _label(run: dict[str, Any]) -> str:
    system = run["system"]
    return str(system.get("retriever") or system.get("answerer") or "?")


def _generation_lines(
    label: str, rec: dict[str, Any], case: GoldenCase | None, metric: str
) -> list[str]:
    """What a quality failure needs: the answer, what it cited, and why the judge said no."""
    answer = " ".join(str(rec.get("answer") or "").split())
    if len(answer) > 400:
        answer = answer[:397] + "..."
    state = f"refused ({rec.get('refusal_reason')})" if rec.get("refused") else "answered"
    lines = [f"  {label}: {metric}={rec['metrics'].get(metric)}  {state}"]
    if case is not None and getattr(case, "value", None):
        lines.append(f"    expected value: {case.value}")
    if case is not None and getattr(case, "expected_behavior", None):
        lines.append(f"    expected behaviour: {case.expected_behavior}")
    lines.append(f"    answer: {answer or '(none)'}")
    cited = rec.get("cited_uris") or []
    lines.append(f"    cited: {'; '.join(cited) if cited else '(nothing)'}")
    context = rec.get("context_uris") or []
    if context:
        lines.append(f"    passages given to the model came from: {'; '.join(context[:5])}")
    verdict = rec.get("judge")
    if verdict:
        lines.append(
            f"    judge: correct={verdict.get('correct')} faithful={verdict.get('faithful')}"
            f" relevant={verdict.get('relevant')} - {verdict.get('reason')}"
        )
    return lines


def format_strata(runs: list[dict[str, Any]], metric: str) -> str:
    """One row per stratum, one column per run: the mean of ``metric`` and the case count."""
    labels = [_label(r) for r in runs]
    strata = sorted({s for r in runs for s in r["by_stratum"]})
    width = max(len(s) for s in strata) if strata else 10
    lines = [f"{metric} by stratum (mean over scored cases; n = cases in the stratum)"]
    lines.append(f"{'stratum':{width}}  {'n':>4}" + "".join(f"  {label:>18}" for label in labels))
    for stratum in strata:
        n = max(r["by_stratum"].get(stratum, {}).get("cases", 0) for r in runs)
        cells = []
        for r in runs:
            mean = r["by_stratum"].get(stratum, {}).get("means", {}).get(metric)
            cells.append(f"{mean:>18.3f}" if mean is not None else f"{'-':>18}")
        lines.append(f"{stratum:{width}}  {n:>4}" + "  ".join([""] + cells))
    return "\n".join(lines)
