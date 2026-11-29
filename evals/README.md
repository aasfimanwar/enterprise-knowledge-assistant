# evals/

Committed evaluation artefacts. Runs themselves go to `data/evals/runs/` (not committed); a run
that matters is summarised into `RESULTS.md` with `eka eval results-entry --append`.

| File | What it is |
|---|---|
| `golden_v1.jsonl` | The golden set (166 cases, dev/test split). Rebuild with `eka eval build-golden`; a test fails if this file and the builder disagree. |
| `cassettes/llm.jsonl` | Recorded generator and judge calls, keyed by a hash of the full request. CI replays it and never calls a model. Created by `eka eval generation --mode record`. |
| `thresholds.json` | CI floors: the lower bound of the baseline run's 95% interval. Created by `eka eval thresholds <run>`. Absent until the first real LITE baseline. |
| `judge_calibration.json` | Judge-versus-human agreement. Created by `eka eval calibration-report`. Absent until the grading pass is done. |
| `test_access.log` | One line each time the locked test split is used. Should stay empty until the final report. |

Changing the golden set, the generation or judge prompt, or the model changes the hashes: thresholds
become stale and replay fails with "re-record required". That is intended.
