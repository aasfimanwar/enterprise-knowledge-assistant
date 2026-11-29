"""``eka eval ...``: golden set, retrieval and generation runs, comparison, gate, calibration."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from pydantic import SecretStr

from eka.config import Settings
from eka.evals import calibration as cal
from eka.evals import golden as gold
from eka.evals import report, runner
from eka.evals.generation import run_generation_eval
from eka.evals.metrics import AccessOracle
from eka.ingestion.state import StateDb
from eka.llm.base import BudgetExceededError, LLMClient, LLMError, RateLimitedError, ReplayMissError
from eka.llm.budget import BudgetedClient, RequestBudget
from eka.llm.config import LLM_CONFIG, ModelRole, load_llm_config
from eka.llm.providers import GeminiClient, GroqClient
from eka.llm.record_replay import RecordReplayClient
from eka.principals import load_directory
from eka.retrieval.baseline import DenseRetriever
from eka.vectorstore.base import IndexSpec
from eka.vectorstore.qdrant_local import QdrantLocalStore

EVALS_DIR = Path("evals")
GOLDEN_PATH = EVALS_DIR / gold.GOLDEN_NAME
CASSETTE = EVALS_DIR / "cassettes" / "llm.jsonl"
THRESHOLDS = EVALS_DIR / "thresholds.json"
RUNS_DIR = Path("data/evals/runs")
EXIT_REPLAY_MISS = 3
EXIT_LIMIT = 4


def add_eval_parser(sub: Any, add_common: Any) -> None:
    ev = sub.add_parser("eval", help="evaluation harness (Phase 2)")
    esub = ev.add_subparsers(dest="eval_command", required=True)

    bg = esub.add_parser("build-golden", help="derive the golden set from the planted facts")
    bg.add_argument("--truth", type=Path, default=Path("corpus/ground_truth"))
    bg.add_argument("--out", type=Path, default=GOLDEN_PATH)
    bg.add_argument("--seed", type=int, default=2025)

    def split_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--split", choices=("dev", "test", "all"), default="dev")
        p.add_argument("--unlock-test", action="store_true", help="final report only; logged")
        p.add_argument("--golden", type=Path, default=GOLDEN_PATH)
        p.add_argument("--corpus", type=Path, default=Path("corpus/synthetic"))
        p.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
        p.add_argument("--limit", type=int, default=None, help="first N cases (smoke runs)")

    r = esub.add_parser("retrieval", help="score retrieval on the golden set")
    add_common(r)
    split_args(r)

    c = esub.add_parser("compare", help="paired bootstrap of run B against run A")
    c.add_argument("run_a", type=Path)
    c.add_argument("run_b", type=Path)

    t = esub.add_parser("thresholds", help="write CI floors from a baseline dev run")
    t.add_argument("run", type=Path)
    t.add_argument("--out", type=Path, default=THRESHOLDS)

    g = esub.add_parser("gate", help="run retrieval on dev and check leaks and thresholds")
    add_common(g)
    split_args(g)
    g.add_argument("--thresholds", type=Path, default=THRESHOLDS)

    gen = esub.add_parser("generation", help="answer and judge the golden set (record/replay)")
    add_common(gen)
    split_args(gen)
    gen.add_argument("--mode", choices=("replay", "record", "live"), default="replay")
    gen.add_argument("--cassette", type=Path, default=CASSETTE)
    gen.add_argument("--llm-config", type=Path, default=LLM_CONFIG)

    ge = esub.add_parser("results-entry", help="print (or append) a RESULTS.md entry for a run")
    ge.add_argument("run", type=Path)
    ge.add_argument("--append", action="store_true")
    ge.add_argument("--results", type=Path, default=Path("RESULTS.md"))

    gs = esub.add_parser("grading-sheet", help="human grading sheet over the system's answers")
    gs.add_argument("run", type=Path, help="a generation run that covers the calibration cases")
    gs.add_argument("--key", type=Path, required=True)
    gs.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    gs.add_argument("--out", type=Path, default=Path("data/labelling/grading_sheet.csv"))

    cr = esub.add_parser("calibration-report", help="compare labels and judge with a person")
    cr.add_argument("--labels", type=Path, required=True)
    cr.add_argument("--key", type=Path, required=True)
    cr.add_argument("--run", type=Path, default=None)
    cr.add_argument("--grades", type=Path, default=None)
    cr.add_argument("--out", type=Path, default=report.CALIBRATION_FILE)


def _build_stack(args: argparse.Namespace) -> tuple[Any, ...]:
    from eka.cli import index_paths, make_embedder

    index_dir, state_path = index_paths(args.data_dir, args.profile)
    if not state_path.exists():
        raise SystemExit(f"no index for profile {args.profile!r}; run: eka ingest --profile ...")
    embedder = runner.TimedEmbedder(make_embedder(args.profile, args.data_dir))
    store = QdrantLocalStore(index_dir)
    state = StateDb(state_path)
    store.ensure_index(IndexSpec(embedder.model_name, embedder.runtime, embedder.dim))
    retriever = DenseRetriever(embedder, store, state)
    directory = load_directory(args.corpus / "principals.json")
    oracle = AccessOracle(args.corpus / "manifest.jsonl", directory)
    return embedder, store, state, retriever, directory, oracle


def _cases(args: argparse.Namespace) -> tuple[list[gold.GoldenCase], str]:
    runner.ensure_split_allowed(args.split, args.unlock_test)
    cases = gold.select_split(gold.load_golden(args.golden), args.split)
    if args.limit:
        cases = cases[: args.limit]
    return cases, gold.golden_version(args.golden)


def _print_retrieval(run: dict[str, Any]) -> None:
    print(
        f"run {run['run_id']}  ({run['golden']['cases']} cases, golden {run['golden']['version']})"
    )
    if not run["reportable"]:
        print("NOTE: stand-in embedder; these numbers are plumbing checks, not results.")
    for name, ci in run["metrics"].items():
        print(f"  {name:14} {report._ci(ci)}")
    lk = run["leaks"]
    print(f"  leaks: {lk}")
    lat = run["latency_ms"]
    print(f"  latency p50/p95/p99: total {report._lat(lat['total'])}")
    peak = run["peak_memory_mib"]
    print(f"  elapsed {run['elapsed_s']}s; peak memory {peak and round(peak)} MiB")


def _live_client(role: ModelRole, settings: Settings) -> LLMClient:
    key: SecretStr | None
    if role.provider == "gemini":
        key = settings.gemini_api_key
    elif role.provider == "groq":
        key = settings.groq_api_key
    else:
        raise SystemExit(f"no live client for provider {role.provider!r}")
    if key is None:
        env = f"EKA_{role.provider.upper()}_API_KEY"
        raise SystemExit(f"{env} is not set; add it to .env (never commit it)")
    return GeminiClient(key) if role.provider == "gemini" else GroqClient(key)


def cmd_eval(args: argparse.Namespace) -> int:
    sub = args.eval_command
    if sub == "build-golden":
        facts = [
            json.loads(line)
            for line in (args.truth / "planted_facts.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        from eka.corpus.calibration import select_cases

        keys = {(c["fact_id"], c["variant"]) for c in select_cases(facts, args.seed)}
        cases = gold.build_golden(facts, keys, args.seed)
        version = gold.write_golden(args.out, cases)
        print(f"wrote {len(cases)} cases to {args.out} ({version})")
        strata = sorted({c.stratum for c in cases})
        for s in strata:
            dev = sum(1 for c in cases if c.stratum == s and c.split == "dev")
            test = sum(1 for c in cases if c.stratum == s and c.split == "test")
            print(f"  {s:18} dev {dev:3}  test {test:3}")
        return 0

    if sub == "compare":
        result = runner.compare_runs(runner.load_run(args.run_a), runner.load_run(args.run_b))
        print(f"{result['b']} against {result['a']} on {result['cases']} shared cases")
        print(f"config diff: {result['config_diff'] or 'none'}")
        for name, row in result["metrics"].items():
            d = row["diff"]
            print(
                f"  {name:14} {row['a']:.3f} -> {row['b']:.3f}  diff {d['mean']:+.3f} "
                f"[{d['lo']:+.3f}, {d['hi']:+.3f}]  {row['verdict']}"
            )
        return 0

    if sub == "thresholds":
        data = runner.thresholds_from_run(runner.load_run(args.run))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {args.out}: {data['min']}")
        return 0

    if sub == "results-entry":
        run = runner.load_run(args.run)
        if args.append:
            report.append_to_results(args.results, run)
            print(f"appended {run['run_id']} to {args.results}")
        else:
            print(report.format_entry(run))
        return 0

    if sub == "grading-sheet":
        run = runner.load_run(args.run)
        key = cal.load_key(args.key)
        refs = {c.id: c.expected_answer for c in gold.load_golden(args.golden)}
        n = cal.write_grading_sheet(args.out, key, run, refs)
        print(f"wrote {n} answers to {args.out}; grade human_correct and human_faithful yes/no")
        return 0

    if sub == "calibration-report":
        return _calibration_report(args)

    try:
        cases, version = _cases(args)
    except runner.TestSplitLockedError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    embedder, store, state, retriever, directory, oracle = _build_stack(args)
    try:
        counts = state.counts()
        if sub in {"retrieval", "gate"}:
            run = runner.run_retrieval_eval(
                retriever,
                embedder,
                cases,
                oracle=oracle,
                directory=directory,
                profile=args.profile,
                split=args.split,
                golden_version=version,
                index_counts=counts,
            )
            if args.split != "dev":
                runner.log_test_access(run["run_id"])
            path = runner.save_run(run, args.runs_dir)
            _print_retrieval(run)
            print(f"saved {path}")
            if sub == "gate":
                thresholds = (
                    json.loads(args.thresholds.read_text(encoding="utf-8"))
                    if args.thresholds.exists()
                    else None
                )
                if thresholds is None:
                    print("no thresholds committed yet: only the leak check is enforced")
                problems = runner.check_gate(run, thresholds)
                for p in problems:
                    print(f"GATE FAIL: {p}")
                return 1 if problems else 0
            return 0
        return _generation(args, cases, version, embedder, retriever, directory, oracle, counts)
    finally:
        store.close()
        state.close()


def _generation(
    args: argparse.Namespace,
    cases: list[gold.GoldenCase],
    version: str,
    embedder: Any,
    retriever: Any,
    directory: Any,
    oracle: Any,
    counts: dict[str, int],
) -> int:
    llm = load_llm_config(args.llm_config)
    settings = Settings()
    live_gen: LLMClient | None = None
    live_judge: LLMClient | None = None
    if args.mode != "replay":
        budget = RequestBudget(args.data_dir / "llm_budget.json", llm.requests_per_day)
        live_gen = BudgetedClient(_live_client(llm.generator, settings), budget)
        live_judge = BudgetedClient(_live_client(llm.judge, settings), budget)
    # One cassette for both roles: the key hashes the model, so the two never collide.
    generator = RecordReplayClient(live_gen, args.cassette, args.mode)
    judge = RecordReplayClient(live_judge, args.cassette, args.mode)
    try:
        run = run_generation_eval(
            retriever,
            embedder,
            cases,
            oracle=oracle,
            directory=directory,
            generator=generator,
            judge=judge,
            llm=llm,
            profile=args.profile,
            split=args.split,
            golden_version=version,
            mode=args.mode,
            index_counts=counts,
        )
    except ReplayMissError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return EXIT_REPLAY_MISS
    except (BudgetExceededError, RateLimitedError) as exc:
        print(
            f"STOPPED: {exc}\nRecorded calls are kept; re-run the same command to resume.",
            file=sys.stderr,
        )
        return EXIT_LIMIT
    except LLMError as exc:
        print(f"LLM error: {exc}", file=sys.stderr)
        return 1
    if args.split != "dev":
        runner.log_test_access(run["run_id"])
    path = runner.save_run(run, args.runs_dir)
    print(f"run {run['run_id']} ({run['golden']['cases']} cases, mode {args.mode})")
    print(
        f"  cassette hits {generator.hits + judge.hits}, "
        f"live calls {generator.live_calls + judge.live_calls}"
    )
    for name, ci in run["metrics"].items():
        print(f"  {name:20} {report._ci(ci)}")
    print(f"  judge parse failures: {run['judge_errors']}; leaks: {run['leaks']}")
    print(f"  judge: {report.judge_calibration_status(run)}")
    print(f"saved {path}")
    return 0


def _calibration_report(args: argparse.Namespace) -> int:
    key = cal.load_key(args.key)
    labels = cal.load_labels(args.labels)
    gv = cal.golden_vs_human(key, labels)
    print(f"golden set vs human: {gv['labelled']} of {gv['of']} cases labelled")
    print(
        f"  should-refuse agreement {gv['should_refuse_agreement']}, "
        f"kappa {gv['should_refuse_kappa']}"
    )
    for d in gv["disagreements"]:
        print(f"  DISAGREE case {d['case_no']} ({d['stratum']}): {d['question']}")
        print(f"    planted {d['planted_should_refuse']}, human {d['human_should_refuse']}")
    if args.run and args.grades:
        run = runner.load_run(args.run)
        grades = cal.load_labels(args.grades)
        disputed = {d["case_no"] for d in gv["disagreements"]}
        full = cal.judge_vs_human(key, run, grades)
        clean = cal.judge_vs_human(key, run, grades, exclude_case_nos=disputed)
        print("judge vs human (all graded cases the judge scored):")
        print(f"  {json.dumps(full)}")
        print(f"judge vs human (excluding {len(disputed)} disputed references):")
        print(f"  {json.dumps(clean)}")
        out = {
            "judge_model": run["system"]["judge"]["model"],
            "judge_prompt": run["system"]["judge_prompt"],
            "run": run["run_id"],
            "n_note": "30 cases give wide intervals; agreement is indicative, not precise",
            **full,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print("(add --run and --grades after the grading pass to calibrate the judge)")
    return 0
