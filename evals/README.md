# evals/

Committed evaluation artefacts. Runs themselves go to `data/evals/runs/` (not committed); a run
that matters is summarised into `RESULTS.md` with `eka eval results-entry --append`.

| File | What it is |
|---|---|
| `golden_v2.jsonl` | The current golden set: 166 v1 cases plus 56 paraphrase cases (222), dev/test split. Rebuild with `eka eval build-golden`; a test fails if this file and the builder disagree. |
| `golden_v1.jsonl` | The first golden set, kept unchanged so earlier runs stay reproducible (hash `golden-6d228e6a96a7`). The CI gate is pinned to it until thresholds are regenerated on v2. |
| `paraphrases.jsonl` | The 56 reworded questions, one per source case. Review these by hand; editing one changes the golden hash. |
| `cassettes/llm.jsonl` | Recorded generator and judge calls, keyed by a hash of the full request. CI replays it and never calls a model. Created by `eka eval generation --mode record`. |
| `thresholds.json` | CI floors: the lower bound of the baseline run's 95% interval, for one retriever on one golden set. Created by `eka eval thresholds <run>`; the gate fails if either differs from the run it checks. |
| `judge_calibration.json` | Judge-versus-human agreement. Created by `eka eval calibration-report`. Absent until the grading pass is done. |
| `test_access.log` | One line each time the locked test split is used. Should stay empty until the final report. |

Changing the golden set, the generation or judge prompt, or the model changes the hashes: thresholds
become stale and replay fails with "re-record required". That is intended.
