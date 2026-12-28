"""``eka eval ...``: golden set, retrieval and generation runs, comparison, gate, calibration."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from eka.config import Settings
from eka.evals import calibration as cal
from eka.evals import failures, refusal, report, runner
from eka.evals import golden as gold
from eka.evals.generation import run_generation_eval
from eka.evals.metrics import AccessOracle
from eka.generation.grounded import GroundedAnswerer
from eka.generation.threshold import (
    THRESHOLD_PATH,
    RefusalThreshold,
    ThresholdError,
    load_threshold,
)
from eka.ingestion.state import StateDb
from eka.llm.base import BudgetExceededError, LLMClient, LLMError, RateLimitedError, ReplayMissError
from eka.llm.budget import BudgetedClient, PacedClient, RequestBudget
from eka.llm.config import LLM_CONFIG, ModelRole, load_llm_config
from eka.llm.factory import MissingKeyError, live_client
from eka.llm.record_replay import RecordReplayClient
from eka.principals import load_directory
from eka.retrieval.factory import DEFAULT_RETRIEVER, RETRIEVER_CHOICES, build_retriever
from eka.security.output import default_cleaner
from eka.vectorstore.base import IndexSpec
from eka.vectorstore.qdrant_local import QdrantLocalStore

EVALS_DIR = Path("evals")
GOLDEN_PATH = EVALS_DIR / gold.GOLDEN_NAME
PARAPHRASES = EVALS_DIR / "paraphrases.jsonl"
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
    bg.add_argument("--paraphrases", type=Path, default=PARAPHRASES)

    def split_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--split", choices=("dev", "test", "all"), default="dev")
        p.add_argument("--unlock-test", action="store_true", help="final report only; logged")
        p.add_argument("--golden", type=Path, default=GOLDEN_PATH)
        p.add_argument("--corpus", type=Path, default=Path("corpus/synthetic"))
        p.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
        p.add_argument("--limit", type=int, default=None, help="first N cases (smoke runs)")
        p.add_argument("--retriever", choices=RETRIEVER_CHOICES, default=DEFAULT_RETRIEVER)

    r = esub.add_parser("retrieval", help="score retrieval on the golden set")
    add_common(r)
    split_args(r)

    ab = esub.add_parser("ablate", help="run several retriever configurations and compare them")
    add_common(ab)
    ab.add_argument("--split", choices=("dev",), default="dev", help="ablations use dev only")
    ab.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    ab.add_argument("--corpus", type=Path, default=Path("corpus/synthetic"))
    ab.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    ab.add_argument("--limit", type=int, default=None)
    ab.add_argument(
        "--configs",
        default=",".join(RETRIEVER_CHOICES),
        help="comma list, run in this order (put memory-hungry ones last)",
    )
    ab.add_argument("--append-results", action="store_true", help="log each run in RESULTS.md")
    ab.add_argument("--results", type=Path, default=Path("RESULTS.md"))

    fl = esub.add_parser(
        "failures", help="list the cases a metric fails on, across one or more runs"
    )
    fl.add_argument("runs", type=Path, nargs="+")
    fl.add_argument("--metric", default="recall@5")
    fl.add_argument("--any", action="store_true", help="cases failing in any run (default: all)")
    fl.add_argument("--golden", type=Path, default=GOLDEN_PATH)

    st = esub.add_parser("strata", help="a metric per stratum, side by side for several runs")
    st.add_argument("runs", type=Path, nargs="+")
    st.add_argument("--metric", default="recall@5")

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
    g.add_argument("--refusal-threshold", type=Path, default=THRESHOLD_PATH)

    gen = esub.add_parser("generation", help="answer and judge the golden set (record/replay)")
    add_common(gen)
    split_args(gen)
    gen.add_argument("--mode", choices=("replay", "record", "live"), default="replay")
    gen.add_argument("--cassette", type=Path, default=CASSETTE)
    gen.add_argument("--llm-config", type=Path, default=LLM_CONFIG)
    gen.add_argument("--answerer", choices=("grounded", "baseline"), default="grounded")
    gen.add_argument("--threshold", type=Path, default=THRESHOLD_PATH)

    cr0 = esub.add_parser(
        "calibrate-refusal", help="choose the evidence threshold below which the service refuses"
    )
    cr0.add_argument(
        "run", type=Path, help="a dev retrieval run made with a dense or hybrid retriever"
    )
    cr0.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    cr0.add_argument("--out", type=Path, default=THRESHOLD_PATH)
    cr0.add_argument("--target", type=float, default=refusal.DEFAULT_TARGET)

    cc = esub.add_parser(
        "calibrate-cache", help="choose the similarity at which a cached answer may be reused"
    )
    cc.add_argument("--profile", default="lite")
    cc.add_argument("--data-dir", type=Path, default=Path("data"))
    cc.add_argument("--golden", type=Path, default=Path("evals/golden_v2.jsonl"))
    cc.add_argument("--out", type=Path, default=Path("evals/cache_threshold.json"))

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


def _build_stack(args: argparse.Namespace, retriever_name: str | None = None) -> tuple[Any, ...]:
    from eka.cli import index_paths, make_embedder

    index_dir, state_path = index_paths(args.data_dir, args.profile)
    if not state_path.exists():
        raise SystemExit(f"no index for profile {args.profile!r}; run: eka ingest --profile ...")
    embedder = runner.TimedEmbedder(make_embedder(args.profile, args.data_dir))
    store = QdrantLocalStore(index_dir)
    state = StateDb(state_path)
    store.ensure_index(IndexSpec(embedder.model_name, embedder.runtime, embedder.dim))
    retriever = build_retriever(
        retriever_name or args.retriever,
        embedder=embedder,
        store=store,
        state=state,
        profile=args.profile,
        data_dir=args.data_dir,
    )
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
    try:
        return live_client(role, settings)
    except MissingKeyError as exc:
        raise SystemExit(str(exc)) from exc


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
        paraphrases = gold.load_paraphrases(args.paraphrases) if args.paraphrases.exists() else {}
        cases = gold.build_golden(facts, keys, args.seed, paraphrases)
        version = gold.write_golden(args.out, cases)
        print(f"wrote {len(cases)} cases to {args.out} ({version})")
        strata = sorted({c.stratum for c in cases})
        for s in strata:
            dev = sum(1 for c in cases if c.stratum == s and c.split == "dev")
            test = sum(1 for c in cases if c.stratum == s and c.split == "test")
            print(f"  {s:18} dev {dev:3}  test {test:3}")
        return 0

    if sub == "failures":
        loaded = [runner.load_run(p) for p in args.runs]
        golden = {c.id: c for c in gold.load_golden(args.golden)}
        ids = failures.failing_ids(loaded, args.metric, require_all=not args.any)
        print(failures.format_failures(loaded, ids, golden, args.metric, require_all=not args.any))
        return 0

    if sub == "calibrate-refusal":
        golden_cases = {c.id: c for c in gold.load_golden(args.golden)}
        try:
            calibrated = refusal.calibrate(runner.load_run(args.run), golden_cases, args.target)
        except ValueError as exc:
            print(f"cannot calibrate: {exc}", file=sys.stderr)
            return 2
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(calibrated.model_dump_json(indent=1) + "\n", encoding="utf-8")
        _print_refusal(calibrated)
        print(f"wrote {args.out}")
        return 0

    if sub == "calibrate-cache":
        from eka.cache.calibrate import calibrate
        from eka.cli import make_embedder

        embedder = make_embedder(args.profile, args.data_dir)
        try:
            version = gold.golden_version(args.golden)
            found = calibrate(gold.load_golden(args.golden), embedder, version)
        except ValueError as exc:
            print(f"cannot calibrate: {exc}", file=sys.stderr)
            return 2
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(found.model_dump_json(indent=1) + "\n", encoding="utf-8")
        print(
            f"threshold {found.threshold:.4f} (highest wrong-pair score {found.max_negative:.4f})"
        )
        print(f"  paraphrases that would hit: {found.paraphrase_hits} of {found.paraphrase_pairs}")
        print(f"  different-question pairs checked: {found.negative_pairs}, false hits: 0")
        print(f"wrote {args.out}")
        return 0

    if sub == "strata":
        print(failures.format_strata([runner.load_run(p) for p in args.runs], args.metric))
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

    if sub == "ablate":
        return _ablate(args)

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
                problems += _refusal_problems(run, args.refusal_threshold)
                for p in problems:
                    print(f"GATE FAIL: {p}")
                return 1 if problems else 0
            return 0
        return _generation(args, cases, version, embedder, retriever, directory, oracle, counts)
    finally:
        store.close()
        state.close()


def _paced(client: LLMClient, llm: Any) -> LLMClient:
    """Space this provider's live calls if config/llm.yaml sets requests_per_minute for it."""
    per_minute = llm.requests_per_minute.get(client.provider)
    return PacedClient(client, per_minute) if per_minute else client


def _recordings(cassette: Path) -> int:
    try:
        return sum(1 for line in cassette.read_text(encoding="utf-8").splitlines() if line.strip())
    except OSError:
        return 0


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
        live_gen = BudgetedClient(_paced(_live_client(llm.generator, settings), llm), budget)
        live_judge = BudgetedClient(_paced(_live_client(llm.judge, settings), llm), budget)
    answerer: GroundedAnswerer | None = None
    if args.answerer == "grounded":
        tau: float | None = None
        try:
            tau = load_threshold(
                args.threshold,
                embedder_model=embedder.model_name,
                embedding_dim=embedder.dim,
            ).threshold
        except ThresholdError as exc:
            print(f"NOTE: {exc}; pre-model refusal is off for this run", file=sys.stderr)
    # One cassette for both roles: the key hashes the model, so the two never collide.
    generator = RecordReplayClient(live_gen, args.cassette, args.mode)
    judge = RecordReplayClient(live_judge, args.cassette, args.mode)
    if args.answerer == "grounded":
        answerer = GroundedAnswerer(
            generator, llm.generator, threshold=tau, cleaner=default_cleaner()
        )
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
            answerer=answerer,
        )
    except ReplayMissError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return EXIT_REPLAY_MISS
    except (BudgetExceededError, RateLimitedError) as exc:
        spent = isinstance(exc, BudgetExceededError) or getattr(exc, "daily", False)
        wait = getattr(exc, "retry_after", None)
        advice = (
            "A daily limit is used up. Some providers' daily windows roll, so capacity comes "
            "back gradually: run the same command again in about "
            f"{max(1, round(wait / 60))} minutes, or tomorrow, and it resumes."
            if spent and wait
            else "A daily limit is used up: run the same command again tomorrow (after 00:00 UTC)."
            if spent
            else "A per-minute limit was hit: wait a minute and run the same command again, or "
            "lower requests_per_minute in config/llm.yaml."
        )
        print(
            f"STOPPED: {exc}\n{advice}\nRecorded calls are kept (the cassette holds "
            f"{_recordings(args.cassette)} so far); re-running resumes where this stopped.",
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


ABLATION_METRICS = ("recall@1", "recall@5", "mrr@10", "ndcg@10")


def _ablate(args: argparse.Namespace) -> int:
    """Each configuration runs on the same dev cases; every one is compared with the first."""
    names = [n.strip() for n in args.configs.split(",") if n.strip()]
    unknown = [n for n in names if n not in RETRIEVER_CHOICES]
    if unknown:
        print(f"unknown configuration(s): {', '.join(unknown)}", file=sys.stderr)
        return 2
    args.unlock_test = False
    cases, version = _cases(args)
    runs: list[dict[str, Any]] = []
    for name in names:
        embedder, store, state, retriever, directory, oracle = _build_stack(args, name)
        try:
            run = runner.run_retrieval_eval(
                retriever,
                embedder,
                cases,
                oracle=oracle,
                directory=directory,
                profile=args.profile,
                split="dev",
                golden_version=version,
                index_counts=state.counts(),
            )
        finally:
            store.close()
            state.close()
        run["ablation_config"] = name
        runner.save_run(run, args.runs_dir)
        if args.append_results:
            report.append_to_results(args.results, run)
        runs.append(run)
        print(f"ran {name}: {run['run_id']}")
    base = runs[0]
    print(f"\nablation on {len(cases)} dev cases, profile {args.profile}; baseline = {names[0]}")
    print("peak memory is cumulative within one process: configurations run lightest first")
    header = f"{'config':18}" + "".join(f"{m:>26}" for m in ABLATION_METRICS)
    print(header + f"{'p95 ms':>9}{'peak MiB':>10}{'leaks':>7}")
    for name, run in zip(names, runs, strict=True):
        cells = []
        for metric in ABLATION_METRICS:
            mean = run["metrics"][metric]["mean"]
            if run is base:
                cells.append(f"{mean:.3f}")
            else:
                paired = runner.compare_runs(base, run)["metrics"][metric]
                d = paired["diff"]
                cells.append(f"{mean:.3f} {d['mean']:+.3f} [{paired['verdict']}]")
        p95 = run["latency_ms"]["total"]["p95"]
        peak = run["peak_memory_mib"]
        leaks = (
            run["leaks"]["cases_with_leak"] + run["leaks"]["sweep_leaks"] + run["leaks"]["chunks"]
        )
        print(
            f"{name:18}"
            + "".join(f"{c:>26}" for c in cells)
            + f"{p95:>9.1f}{(peak or 0):>10.0f}{leaks:>7}"
        )
    distractor = {
        n: r["metrics"].get("distractor@5", {}).get("mean")
        for n, r in zip(names, runs, strict=True)
    }
    print(f"stale or conflicting document in top 5: {distractor}")
    return (
        0
        if all(r["leaks"]["cases_with_leak"] == 0 and r["leaks"]["sweep_leaks"] == 0 for r in runs)
        else 1
    )


def _refusal_problems(run: dict[str, Any], path: Path) -> list[str]:
    """A refusal threshold is only valid for the embedder and golden set it was calibrated on."""
    if not path.exists():
        print("no refusal threshold committed yet: pre-model refusal is not gated")
        return []
    try:
        found = RefusalThreshold.model_validate_json(path.read_text(encoding="utf-8"))
    except ValueError:
        return [f"{path} is not a valid refusal threshold file"]
    problems = []
    if found.embedder_model != run["system"].get("embedder"):
        problems.append(
            f"refusal threshold was calibrated for {found.embedder_model}, not "
            f"{run['system'].get('embedder')}; recalibrate"
        )
    if found.golden_version != run["golden"]["version"]:
        problems.append(
            f"refusal threshold was calibrated on {found.golden_version}, not "
            f"{run['golden']['version']}; recalibrate"
        )
    return problems


def _print_refusal(t: RefusalThreshold) -> None:
    over, correct = t.over_refusal, t.correct_refusal
    print(f"threshold {t.threshold:.4f} (target over-refusal <= {t.over_refusal_target:.0%})")
    print(f"  over-refusal on {t.n_answerable} answerable dev cases: {report._ci(over)}")
    print(f"  correct refusal on {t.n_refuse} should-refuse dev cases: {report._ci(correct)}")
    print("  note: these are scores before the model; the model's own refusal catches more")
    for stratum, row in t.by_stratum.items():
        before = row["refused_before_model"]
        print(
            f"  {stratum:18} {row['kind']:10} n={row['cases']:3} "
            f"refused before model {before:3} mean score {row['mean_score']:.3f}"
        )
