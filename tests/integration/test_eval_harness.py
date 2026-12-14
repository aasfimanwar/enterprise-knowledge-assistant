"""The evaluation harness end to end on the real synthetic corpus, offline.

The hashing embedder makes these plumbing checks: they prove the harness measures, compares,
gates and records correctly, not that retrieval is good.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from eka.evals import golden as gold
from eka.evals import report, runner
from eka.evals.generation import run_generation_eval
from eka.evals.metrics import AccessOracle
from eka.llm.base import LLMRequest, ReplayMissError
from eka.llm.config import LLMConfig, ModelRole
from eka.llm.providers import FakeClient
from eka.llm.record_replay import RecordReplayClient
from eka.principals import Directory, load_directory
from eka.retrieval.baseline import DenseRetriever
from tests.helpers import Stack

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "corpus" / "synthetic"
GOLDEN = ROOT / "evals" / gold.GOLDEN_NAME


class Harness:
    def __init__(self) -> None:
        self.stack = Stack(CORPUS, source="synthetic")
        self.stack.run()
        self.timer = runner.TimedEmbedder(self.stack.embedder)
        self.retriever = DenseRetriever(self.timer, self.stack.store, self.stack.state)
        self.directory: Directory = load_directory(CORPUS / "principals.json")
        self.oracle = AccessOracle(CORPUS / "manifest.jsonl", self.directory)
        self.cases = gold.load_golden(GOLDEN)
        self.version = gold.golden_version(GOLDEN)

    def retrieval(self, split: str = "dev", limit: int | None = None) -> dict[str, Any]:
        cases = gold.select_split(self.cases, split)[:limit]
        return runner.run_retrieval_eval(
            self.retriever,
            self.timer,
            cases,
            oracle=self.oracle,
            directory=self.directory,
            profile="hashing",
            split=split,
            golden_version=self.version,
            index_counts=self.stack.state.counts(),
        )


@pytest.fixture(scope="module")
def harness() -> Iterator[Harness]:
    h = Harness()
    yield h
    h.stack.close()


def test_retrieval_run_has_metrics_leak_counts_and_latency(harness: Harness) -> None:
    run = harness.retrieval()
    assert run["kind"] == "retrieval" and run["reportable"] is False
    assert run["golden"]["cases"] == len(gold.select_split(harness.cases, "dev"))
    for name in ("recall@1", "recall@5", "mrr@10", "ndcg@10"):
        entry = run["metrics"][name]
        assert 0 <= entry["lo"] <= entry["mean"] <= entry["hi"] <= 1
    assert run["leaks"] == {
        "cases_with_leak": 0,
        "chunks": 0,
        "acl_dropped": 0,
        "sweep_queries": run["leaks"]["sweep_queries"],
        "sweep_leaks": 0,
    }
    assert run["leaks"]["sweep_queries"] > 0
    assert run["latency_ms"]["total"]["p95"] is not None
    assert run["latency_ms"]["embed"]["p50"] is not None
    assert {"answerable", "access_denied", "multi_hop"} <= set(run["by_stratum"])
    assert run["config_hash"] in run["run_id"]


def test_the_oracle_catches_a_leak_the_index_would_not_report(harness: Harness) -> None:
    class Leaky:
        """A retriever whose filter is broken: it ignores the caller's principals."""

        def __init__(self, inner: DenseRetriever) -> None:
            self.inner = inner

        def retrieve(
            self, query: str, principals: frozenset[str], top_k: int = 5, **kw: Any
        ) -> Any:
            admin = frozenset({"*", "group:executives", "group:hr", "group:hr-managers"})
            admin |= {"group:all-staff", "group:finance", "user:alice", "user:frank"}
            return self.inner.retrieve(query, admin, top_k, **kw)

    cases = [c for c in gold.select_split(harness.cases, "dev") if c.stratum == "access_denied"]
    run = runner.run_retrieval_eval(
        Leaky(harness.retriever),  # type: ignore[arg-type]
        harness.timer,
        cases,
        oracle=harness.oracle,
        directory=harness.directory,
        profile="hashing",
        split="dev",
        golden_version=harness.version,
        index_counts={},
    )
    assert run["leaks"]["cases_with_leak"] > 0
    assert any("restricted" in uri for c in run["cases"] for uri in c["leaked_uris"])
    assert runner.check_gate(run, None), "leaks must fail the gate with no thresholds at all"


def test_comparing_a_run_with_itself_claims_nothing(harness: Harness) -> None:
    run = harness.retrieval()
    result = runner.compare_runs(run, run)
    assert result["config_diff"] == {}
    assert {row["verdict"] for row in result["metrics"].values()} == {"no claim"}


def test_comparison_detects_a_real_regression_and_shows_the_config_diff(harness: Harness) -> None:
    a = harness.retrieval()
    b = json.loads(json.dumps(a))
    b["system"]["embedder"] = "other-embedder"
    for case in b["cases"]:
        if "recall@5" in case["metrics"]:
            case["metrics"]["recall@5"] = 0.0
    b["metrics"]["recall@5"]["mean"] = 0.0
    result = runner.compare_runs(a, b)
    assert result["config_diff"]["embedder"][1] == "other-embedder"
    assert result["metrics"]["recall@5"]["verdict"] == "regressed"
    assert result["metrics"]["mrr@10"]["verdict"] == "no claim"


def test_runs_on_different_golden_sets_or_profiles_cannot_be_compared(harness: Harness) -> None:
    a = harness.retrieval(limit=20)
    other = json.loads(json.dumps(a))
    other["golden"]["version"] = "golden-other"
    with pytest.raises(ValueError, match="different golden sets"):
        runner.compare_runs(a, other)
    lite, full = json.loads(json.dumps(a)), json.loads(json.dumps(a))
    lite["profile"], full["profile"] = "lite", "full"
    with pytest.raises(ValueError, match="never mixed"):
        runner.compare_runs(lite, full)


def test_thresholds_come_from_the_ci_lower_bound_and_refuse_stand_in_runs(
    harness: Harness,
) -> None:
    run = harness.retrieval()
    with pytest.raises(ValueError, match="test stand-in"):
        runner.thresholds_from_run(run)
    run["reportable"] = True
    th = runner.thresholds_from_run(run)
    assert th["min"]["recall@5"] == run["metrics"]["recall@5"]["lo"]
    assert runner.check_gate(run, th) == []
    # the same numbers pass; a drop below the floor, a changed golden set or a leak fail
    worse = json.loads(json.dumps(run))
    worse["metrics"]["recall@5"]["mean"] = th["min"]["recall@5"] - 0.01
    assert any("recall@5" in p for p in runner.check_gate(worse, th))
    changed = json.loads(json.dumps(run))
    changed["golden"]["version"] = "golden-other"
    assert any("golden set changed" in p for p in runner.check_gate(changed, th))
    leaky = json.loads(json.dumps(run))
    leaky["leaks"]["chunks"] = 1
    assert any("access leak" in p for p in runner.check_gate(leaky, th))
    test_run = json.loads(json.dumps(run))
    test_run["golden"]["split"] = "test"
    with pytest.raises(ValueError, match="dev-split"):
        runner.thresholds_from_run(test_run)


def test_the_test_split_is_locked_unless_explicitly_unlocked(tmp_path: Path) -> None:
    runner.ensure_split_allowed("dev", False)
    for split in ("test", "all"):
        with pytest.raises(runner.TestSplitLockedError, match="locked"):
            runner.ensure_split_allowed(split, False)
    runner.ensure_split_allowed("test", True)
    log = tmp_path / "evals" / "test_access.log"
    runner.log_test_access("run-1", log)
    assert "run-1 | test split used" in log.read_text(encoding="utf-8")


def test_results_entries_are_refused_for_stand_in_runs_and_land_in_the_right_section(
    harness: Harness, tmp_path: Path
) -> None:
    run = harness.retrieval(limit=40)
    results = tmp_path / "RESULTS.md"
    results.write_text(
        "# Results\n\n## LITE runs\n\nNo runs yet.\n\n"
        "## FULL runs\n\nNo runs yet.\n\n## Notes\n\nx\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="stand-in"):
        report.append_to_results(results, run)
    run["reportable"] = True
    run["profile"] = "lite"
    report.append_to_results(results, run)
    text = results.read_text(encoding="utf-8")
    lite, rest = text.split("## FULL runs")
    assert run["run_id"] in lite and "No runs yet." not in lite
    assert "No runs yet." in rest and "## Notes" in rest
    entry = report.format_entry(run)
    assert "Git SHA" in entry and "Access leaks" in entry and "Latency p50 / p95 / p99" in entry
    assert "recall@5" in entry


# ---- generation -------------------------------------------------------------------------------

LLM = LLMConfig(
    generator=ModelRole(provider="fake", family="google", model="gen-1"),
    judge=ModelRole(provider="fake", family="meta", model="judge-1"),
    requests_per_day={},
)
PASSAGE = re.compile(r"^\[(\d+)\] .*$", re.MULTILINE)


def make_clients(
    cases: list[gold.GoldenCase], cassette: Path, mode: str = "record"
) -> tuple[Any, Any, FakeClient, FakeClient]:
    by_question = {c.question: c for c in cases}

    def generator(req: LLMRequest) -> str:
        user = req.messages[-1].content
        question = user.rsplit("Question: ", 1)[1]
        case = by_question[question]
        if case.expected_behavior == "refuse" or not PASSAGE.search(user):
            return "NOT_ENOUGH_EVIDENCE"
        if case.value and case.value.lower() in user.lower():
            return f"{case.value} [1]"
        return "See the policy [1]."

    def judge(req: LLMRequest) -> str:
        answer = (
            req.messages[-1].content.rsplit("Assistant's answer:\n", 1)[1].split("\n\nGrade")[0]
        )
        ok = "[1]" in answer
        return json.dumps({"faithful": ok, "correct": ok, "relevant": True, "reason": "fake"})

    fake_gen, fake_judge = FakeClient(generator), FakeClient(judge)
    inner_gen = fake_gen if mode != "replay" else None
    inner_judge = fake_judge if mode != "replay" else None
    return (
        RecordReplayClient(inner_gen, cassette, mode),  # type: ignore[arg-type]
        RecordReplayClient(inner_judge, cassette, mode),  # type: ignore[arg-type]
        fake_gen,
        fake_judge,
    )


def gen_run(
    h: Harness, cases: list[gold.GoldenCase], generator: Any, judge: Any, llm: LLMConfig = LLM
) -> dict[str, Any]:
    return run_generation_eval(
        h.retriever,
        h.timer,
        cases,
        oracle=h.oracle,
        directory=h.directory,
        generator=generator,
        judge=judge,
        llm=llm,
        profile="hashing",
        split="dev",
        golden_version=h.version,
        mode="record",
        index_counts={},
    )


def test_generation_run_scores_deterministically_and_replays_identically(
    harness: Harness, tmp_path: Path
) -> None:
    cases = gold.select_split(harness.cases, "dev")[::3]
    cassette = tmp_path / "llm.jsonl"
    gen, judge, fake_gen, fake_judge = make_clients(cases, cassette)
    first = gen_run(harness, cases, gen, judge)
    assert fake_gen.calls == len(cases) and 0 < fake_judge.calls < len(cases)
    assert first["judge_errors"] == 0 and first["judge_calibrated"] is False
    for name in ("answer_correct", "has_citation"):
        assert name in first["metrics"]
    assert first["leaks"]["cases_with_leak"] == 0

    gen2, judge2, g2, j2 = make_clients(cases, cassette, "replay")
    second = gen_run(harness, cases, gen2, judge2)
    assert g2.calls == 0 and j2.calls == 0
    assert gen2.live_calls == 0 and gen2.hits + judge2.hits == fake_gen.calls + fake_judge.calls
    assert second["metrics"] == first["metrics"]
    assert [c["answer"] for c in second["cases"]] == [c["answer"] for c in first["cases"]]


def test_a_changed_prompt_or_model_is_a_replay_miss_not_a_silent_live_call(
    harness: Harness, tmp_path: Path
) -> None:
    cases = gold.select_split(harness.cases, "dev")[:10]
    cassette = tmp_path / "llm.jsonl"
    gen, judge, _, _ = make_clients(cases, cassette)
    gen_run(harness, cases, gen, judge)
    other = LLMConfig(
        generator=ModelRole(provider="fake", family="google", model="gen-2"),
        judge=LLM.judge,
        requests_per_day={},
    )
    rgen, rjudge, _, _ = make_clients(cases, cassette, "replay")
    with pytest.raises(ReplayMissError, match="re-record required"):
        gen_run(harness, cases, rgen, rjudge, other)


def test_a_judge_that_returns_garbage_is_counted_and_excluded(
    harness: Harness, tmp_path: Path
) -> None:
    cases = [c for c in gold.select_split(harness.cases, "dev") if c.value][:8]
    cassette = tmp_path / "llm.jsonl"
    gen, _, _, _ = make_clients(cases, cassette)
    bad_judge = RecordReplayClient(FakeClient(lambda r: "I cannot grade this"), cassette, "record")
    run = gen_run(harness, cases, gen, bad_judge)
    assert run["judge_errors"] > 0
    assert "faithful" not in run["metrics"]
    assert any(c["judge_error"] for c in run["cases"])


def test_a_gate_run_with_a_different_retriever_than_the_thresholds_fails(harness: Harness) -> None:
    run = harness.retrieval()
    run["reportable"] = True
    thresholds = runner.thresholds_from_run(run)
    assert thresholds["retriever"] == "dense-v1"
    other = json.loads(json.dumps(run))
    other["system"]["retriever"] = "hybrid-v1"
    problems = runner.check_gate(other, thresholds)
    assert any("thresholds are for retriever dense-v1" in p for p in problems)
    legacy = {k: v for k, v in thresholds.items() if k != "retriever"}  # written before Phase 3
    assert runner.check_gate(run, legacy) == []


# ---- grounded answerer in the evaluation ------------------------------------------------------


def grounded_clients(
    cases: list[gold.GoldenCase], cassette: Path, mode: str = "record"
) -> tuple[Any, Any, FakeClient, FakeClient]:
    by_question = {c.question: c for c in cases}

    def generator(req: LLMRequest) -> str:
        user = req.messages[-1].content
        case = by_question[user.rsplit("Question: ", 1)[1]]
        if case.expected_behavior == "refuse":
            return "NOT_ENOUGH_EVIDENCE"
        if case.value and case.value.lower() in user.lower():
            return f"{case.value} [1]"
        return "See the policy [1]."

    def judge(req: LLMRequest) -> str:
        answer = (
            req.messages[-1].content.rsplit("Assistant's answer:\n", 1)[1].split("\n\nGrade")[0]
        )
        ok = "[1]" in answer
        return json.dumps({"faithful": ok, "correct": ok, "relevant": True, "reason": "fake"})

    fake_gen, fake_judge = FakeClient(generator), FakeClient(judge)
    live = mode != "replay"
    return (
        RecordReplayClient(fake_gen if live else None, cassette, mode),  # type: ignore[arg-type]
        RecordReplayClient(fake_judge if live else None, cassette, mode),  # type: ignore[arg-type]
        fake_gen,
        fake_judge,
    )


def grounded_run(
    h: Harness,
    cases: list[gold.GoldenCase],
    gen: Any,
    judge: Any,
    threshold: float | None,
) -> dict[str, Any]:
    from eka.generation.grounded import GroundedAnswerer

    return run_generation_eval(
        h.retriever,
        h.timer,
        cases,
        oracle=h.oracle,
        directory=h.directory,
        generator=gen,
        judge=judge,
        llm=LLM,
        profile="hashing",
        split="dev",
        golden_version=h.version,
        mode="record",
        index_counts={},
        answerer=GroundedAnswerer(gen, LLM.generator, threshold=threshold),
    )


def test_the_grounded_answerer_is_recorded_scored_and_replayed(
    harness: Harness, tmp_path: Path
) -> None:
    cases = gold.select_split(harness.cases, "dev")[::4]
    cassette = tmp_path / "llm.jsonl"
    gen, judge, fake_gen, _ = grounded_clients(cases, cassette)
    first = grounded_run(harness, cases, gen, judge, threshold=None)
    assert first["system"]["answerer"] == "grounded"
    assert first["system"]["generation_prompt"] == "grounded-v1"
    assert len(first["system"]["generation_prompt_sha"]) == 12
    assert first["system"]["refusal_threshold"] is None
    assert first["generator_calls"] == fake_gen.calls > 0 and first["refused_before_model"] == 0
    assert {"correct_refusal", "over_refusal", "has_citation"} <= set(first["metrics"])
    conflict = [c for c in cases if c.distractor_uris]
    assert conflict, "the sample must include conflict cases"
    for key in ("authoritative_cited", "distractor_cited", "conflict_correct"):
        assert key in first["metrics"] and 0 <= first["metrics"][key]["mean"] <= 1

    gen2, judge2, g2, j2 = grounded_clients(cases, cassette, "replay")
    second = grounded_run(harness, cases, gen2, judge2, threshold=None)
    assert g2.calls == 0 and j2.calls == 0 and second["metrics"] == first["metrics"]


def test_a_high_threshold_refuses_everything_before_any_model_call(
    harness: Harness, tmp_path: Path
) -> None:
    cases = gold.select_split(harness.cases, "dev")[::6]
    gen, judge, fake_gen, fake_judge = grounded_clients(cases, tmp_path / "llm.jsonl")
    run = grounded_run(harness, cases, gen, judge, threshold=2.0)  # cosine never reaches 2
    assert fake_gen.calls == 0 and fake_judge.calls == 0 and run["generator_calls"] == 0
    assert run["refused_before_model"] == len(cases)
    assert run["system"]["refusal_threshold"] == 2.0
    assert {c["refusal_reason"] for c in run["cases"]} == {"insufficient_evidence"}
    assert run["metrics"]["over_refusal"]["mean"] == 1.0
    assert run["metrics"]["correct_refusal"]["mean"] == 1.0


def test_changing_the_threshold_changes_the_run_configuration(
    harness: Harness, tmp_path: Path
) -> None:
    cases = gold.select_split(harness.cases, "dev")[:6]
    gen, judge, _, _ = grounded_clients(cases, tmp_path / "llm.jsonl")
    a = grounded_run(harness, cases, gen, judge, threshold=None)
    b = grounded_run(harness, cases, gen, judge, threshold=2.0)
    assert a["config_hash"] != b["config_hash"]
