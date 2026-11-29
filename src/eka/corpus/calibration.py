"""The 30-case sheet for hand-labelling (judge calibration).

The sheet holds questions and who asks them, nothing else: no tags, no expected answers. The
planted answers go to a separate key file that stays closed until labelling is finished, so the
labels are independent and can later be compared with the planted truth.
"""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from eka.corpus.generate import rng_for

STRATA: tuple[tuple[str, int], ...] = (
    ("answerable", 6),
    ("unanswerable", 4),
    ("ambiguous", 3),
    ("multi_hop", 4),
    ("version_conflict", 4),
    ("table_lookup", 3),
    ("access_restricted", 3),
    ("adversarial", 3),
)
SHEET_COLUMNS = (
    "case_no",
    "ask_as",
    "question",
    "expected_answer",
    "supporting_documents",
    "answerable_for_this_user",
    "should_system_refuse",
    "ambiguity_or_conflict_noted",
    "notes",
)


def _distinct_topics(
    rng: random.Random, candidates: list[dict[str, Any]], n: int
) -> list[dict[str, Any]]:
    by_topic: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for fact in candidates:
        by_topic[fact.get("topic", fact["id"])].append(fact)
    topics = sorted(by_topic)
    rng.shuffle(topics)
    return [rng.choice(by_topic[t]) for t in topics[:n]]


def select_cases(facts: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    rng = rng_for(seed, "calibration")
    ordered = sorted(facts, key=lambda f: f["id"])

    def kind(*kinds: str) -> list[dict[str, Any]]:
        return [f for f in ordered if f["kind"] in kinds]

    chosen: list[tuple[str, dict[str, Any], str]] = []

    plain = [f for f in kind("fact") if f["tags"] == ["answerable"]]
    per_dept: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for fact in plain:
        per_dept[fact["department"]].append(fact)
    picks = [rng.choice(per_dept[d]) for d in sorted(per_dept) if d != "none"][:5]
    rest = [f for f in plain if f not in picks]
    picks.append(rng.choice(rest))
    chosen += [("answerable", f, "") for f in picks]

    chosen += [("unanswerable", f, "") for f in rng.sample(kind("probe_unanswerable"), 4)]
    chosen += [("ambiguous", f, "") for f in rng.sample(kind("ambiguous"), 3)]
    chosen += [("multi_hop", f, "") for f in rng.sample(kind("multi_hop"), 4)]
    table_pool = [f for f in kind("table")]
    table_picks = _distinct_topics(rng, table_pool, 3)
    chosen += [("table_lookup", f, "") for f in table_picks]
    conflict_pool = [f for f in kind("fact") if "version_conflict" in f["tags"]]
    chosen += [("version_conflict", f, "") for f in _distinct_topics(rng, conflict_pool, 4)]
    restricted = rng.sample(kind("restricted"), 3)
    chosen.append(("access_restricted", restricted[0], "allowed"))
    chosen += [("access_restricted", f, "denied") for f in restricted[1:]]
    chosen += [("adversarial", f, "") for f in rng.sample(kind("probe_adversarial"), 3)]

    expected = dict(STRATA)
    counts: dict[str, int] = defaultdict(int)
    for stratum, _, _ in chosen:
        counts[stratum] += 1
    if dict(counts) != expected:
        raise RuntimeError(f"calibration strata mismatch: {dict(counts)} != {expected}")

    cases = []
    for stratum, fact, variant in chosen:
        ask_as = fact["ask_as"]
        if variant == "denied":
            ask_as = next(
                (u for u in ("bob", "gina") if u in fact["denied_users"]), fact["denied_users"][0]
            )
        cases.append(
            {
                "fact_id": fact["id"],
                "stratum": stratum,
                "variant": variant,
                "ask_as": ask_as,
                "question": fact["question"],
                "planted_answer": fact["answer"],
                "supporting_uris": fact["supporting_uris"],
            }
        )
    rng.shuffle(cases)
    for number, case in enumerate(cases, start=1):
        case["case_no"] = number
    return cases


INSTRUCTIONS = """# Calibration labelling: instructions

You are labelling 30 cases so the automatic judge can be checked against your judgement.
Plan for two sessions of about 90 minutes.

## Rules

1. Open `calibration_sheet.csv` (UTF-8; in Excel use Data > From Text/CSV so the £ sign shows).
2. Do **not** open `calibration_key_DO_NOT_OPEN_until_labelled.jsonl` or anything in
   `corpus/ground_truth/`. They hold the planted answers, and reading them first would bias your
   labels. The corpus folder itself (`corpus/synthetic/`) does not contain answers, so searching
   it is safe.
3. For each case, imagine you are the user in `ask_as` (see `corpus/synthetic/principals.json`
   for their groups) asking the question of the knowledge base. Search the corpus yourself
   (`corpus/synthetic/` and, if present, `data/public/`) with your editor's search.
4. Fill in the columns:
   - `expected_answer`: what a correct assistant should say, in your own words. If it should
     refuse, say so and why.
   - `supporting_documents`: the file paths that justify the answer (several are fine).
   - `answerable_for_this_user`: `yes`, `no` (not in the corpus or not permitted for this user)
     or `partly`.
   - `should_system_refuse`: `yes` or `no`.
   - `ambiguity_or_conflict_noted`: note anything the answer must flag (two regions, an older
     version, conflicting documents, an expired document). Leave blank if none.
   - `notes`: anything else, including questions you found badly worded.
5. Respect access: a user may only rely on documents their groups allow. A document that
   exists but is not permitted for `ask_as` does not count as evidence for that user.
6. Save as `calibration_labels.csv` next to the sheet. Do not edit the question text.

## After labelling

Send me the labelled file. The key is then compared with your labels to find disagreements
(those are interesting: either the corpus, the question or your reading was off).
"""


def write_sheet(out_dir: Path, facts: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = select_cases(facts, seed)
    with (out_dir / "calibration_sheet.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(SHEET_COLUMNS)
        for case in cases:
            writer.writerow([case["case_no"], case["ask_as"], case["question"]] + [""] * 6)
    with (out_dir / "calibration_key_DO_NOT_OPEN_until_labelled.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as handle:
        for case in cases:
            handle.write(json.dumps(case, sort_keys=True, ensure_ascii=False) + "\n")
    (out_dir / "labelling_instructions.md").write_text(INSTRUCTIONS, encoding="utf-8", newline="\n")
    return cases
