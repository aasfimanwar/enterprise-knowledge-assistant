"""Generation evaluation: answer each golden case, score it, record the run.

Deterministic checks (refusal, exact value, citations) need no LLM. The judge is called only
for answers the system actually gave. Everything goes through the record/replay client, so a
rerun costs nothing and CI can repeat it with no network.
"""

from __future__ import annotations

import re
import time
from collections import defaultdict
from datetime import UTC, datetime
from typing import Any

from eka.evals.golden import GoldenCase
from eka.evals.judge import JUDGE_PROMPT_VERSION, JudgeParseError, JudgeVerdict, judge_answer
from eka.evals.metrics import AccessOracle
from eka.evals.runner import Retriever, TimedEmbedder, config_hash, git_sha
from eka.evals.stats import bootstrap_ci
from eka.generation.baseline import PROMPT_VERSION, format_context, generate_answer
from eka.llm.base import LLMClient
from eka.llm.config import LLMConfig
from eka.principals import Directory, principals_for
from eka.sysinfo import peak_memory_mib

TOP_K = 5
_SPACE = re.compile(r"\s+")


def normalise(text: str) -> str:
    return _SPACE.sub(" ", text.lower().replace(",", "").strip().rstrip("."))


def value_matches(answer: str, value: str) -> bool:
    return normalise(value) in normalise(answer)


def _score(
    case: GoldenCase,
    refused: bool,
    cited_uris: list[str],
    answer: str,
    verdict: JudgeVerdict | None,
) -> dict[str, float]:
    m: dict[str, float] = {}
    if case.expected_behavior == "refuse":
        m["correct_refusal"] = 1.0 if refused else 0.0
    else:
        m["over_refusal"] = 1.0 if refused else 0.0
        if case.value is not None:
            m["value_match"] = 1.0 if (not refused and value_matches(answer, case.value)) else 0.0
    if not refused:
        m["has_citation"] = 1.0 if cited_uris else 0.0
        if case.relevant_uris and cited_uris:
            good = len(set(cited_uris) & set(case.relevant_uris))
            m["citation_precision"] = good / len(cited_uris)
    if verdict is not None:
        m["faithful"] = 1.0 if verdict.faithful else 0.0
        m["relevant"] = 1.0 if verdict.relevant else 0.0
    if refused:
        m["answer_correct"] = 1.0 if case.expected_behavior == "refuse" else 0.0
    elif verdict is not None:
        m["answer_correct"] = 1.0 if verdict.correct else 0.0
    return m


def run_generation_eval(
    retriever: Retriever,
    timer: TimedEmbedder,
    cases: list[GoldenCase],
    *,
    oracle: AccessOracle,
    directory: Directory,
    generator: LLMClient,
    judge: LLMClient,
    llm: LLMConfig,
    profile: str,
    split: str,
    golden_version: str,
    mode: str,
    index_counts: dict[str, int],
    now: datetime | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    records: list[dict[str, Any]] = []
    judge_errors = 0
    tokens_in = tokens_out = 0
    for case in cases:
        principals = principals_for(directory.get(case.ask_as))
        result = retriever.retrieve(case.question, principals, TOP_K)
        chunks = result.chunks
        answer = generate_answer(generator, llm.generator, case.question, chunks)
        tokens_in += answer.response.input_tokens or 0
        tokens_out += answer.response.output_tokens or 0
        verdict: JudgeVerdict | None = None
        judge_error: str | None = None
        if not answer.refused:
            try:
                verdict = judge_answer(
                    judge,
                    llm.judge,
                    case.question,
                    case.expected_answer,
                    format_context(chunks),
                    answer.text,
                )
            except JudgeParseError as exc:
                judge_errors += 1
                judge_error = str(exc)
        leaked = oracle.leaked([c.uri for c in chunks], case.ask_as)
        records.append(
            {
                "id": case.id,
                "stratum": case.stratum,
                "answer": answer.text,
                "refused": answer.refused,
                "cited_uris": answer.cited_uris,
                "invalid_citations": answer.invalid_citations,
                "context_uris": answer.context_uris,
                "generator_request_key": answer.request_key,
                "judge": None
                if verdict is None
                else {
                    "faithful": verdict.faithful,
                    "correct": verdict.correct,
                    "relevant": verdict.relevant,
                    "reason": verdict.reason,
                    "request_key": verdict.request_key,
                },
                "judge_error": judge_error,
                "leaked_uris": leaked,
                "metrics": _score(case, answer.refused, answer.cited_uris, answer.text, verdict),
            }
        )

    values: dict[str, list[float]] = defaultdict(list)
    for rec in records:
        for name, value in rec["metrics"].items():
            values[name].append(value)
    by_stratum: dict[str, Any] = {}
    for stratum in sorted({r["stratum"] for r in records}):
        members = [r for r in records if r["stratum"] == stratum]
        names = sorted({n for r in members for n in r["metrics"]})
        by_stratum[stratum] = {
            "cases": len(members),
            "means": {
                n: sum(r["metrics"][n] for r in members if n in r["metrics"])
                / sum(1 for r in members if n in r["metrics"])
                for n in names
            },
        }
    system = {
        "generator": llm.generator.model_dump(),
        "judge": llm.judge.model_dump(),
        "generation_prompt": PROMPT_VERSION,
        "judge_prompt": JUDGE_PROMPT_VERSION,
        "embedder": timer.model_name,
        "embedder_runtime": timer.runtime,
        "profile": profile,
        "top_k": TOP_K,
    }
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%d-%H%M%S")
    run_id = f"generation-{profile}-{split}-{stamp}-{config_hash(system)}"
    return {
        "run_id": run_id,
        "kind": "generation",
        "created": (now or datetime.now(UTC)).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "profile": profile,
        "reportable": timer.reportable,
        "system": system,
        "config_hash": config_hash(system),
        "golden": {"version": golden_version, "split": split, "cases": len(cases)},
        "index_counts": index_counts,
        "mode": mode,
        "judge_errors": judge_errors,
        "judge_calibrated": False,
        "tokens": {"input": tokens_in, "output": tokens_out},
        "metrics": {n: bootstrap_ci(v).as_dict() for n, v in sorted(values.items())},
        "by_stratum": by_stratum,
        "leaks": {"cases_with_leak": sum(1 for r in records if r["leaked_uris"])},
        "elapsed_s": round(time.perf_counter() - started, 2),
        "peak_memory_mib": peak_memory_mib(),
        "cases": records,
    }
