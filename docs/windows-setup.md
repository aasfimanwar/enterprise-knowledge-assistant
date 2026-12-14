# Windows setup (8 GB laptop)

Windows version and Docker status still need confirming on the dev machine. These steps assume
Docker Desktop with the WSL 2 backend.

## 1. Cap WSL2 memory

Create `%UserProfile%\.wslconfig`:

```ini
[wsl2]
memory=3GB
processors=4
```

Then run `wsl --shutdown` in PowerShell and restart Docker Desktop. Windows and the IDE keep the
rest of the RAM. Check usage with `docker stats --no-stream` while the stack is up.

## 2. Tools

```powershell
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
uv python install 3.12
```

## 3. Project

```powershell
uv sync --all-extras
uv run pytest
uv run pre-commit install --hook-type pre-commit --hook-type commit-msg
```

## 4. One-command start

```powershell
docker compose --profile core up --build --wait
Invoke-RestMethod http://127.0.0.1:8000/healthz
docker compose --profile core down
```

## 5. Running rules for this machine

- Start only the profiles the current phase needs. Never run several connector profiles together.
- FULL model profile (`EKA_PROFILE=full`) runs alone, with other services stopped.
- Ollama stays off unless a phase explicitly needs it, and never alongside Docker and evals.
- Run evals sequentially and record peak memory in `RESULTS.md`.

## 6. Running the pipeline (Phase 1)

```powershell
uv run eka doctor
uv run eka corpus verify
uv run eka ingest --profile hashing      # offline smoke test, seconds, not for any reported result
uv run eka ingest --profile lite         # downloads bge-small on first use, then indexes
uv run eka query "How many days of annual leave do UK employees get?" --as bob
uv run eka status
```

`eka doctor` is the first thing to run: it imports every native dependency and says plainly which
ones Windows blocks (WinError 4551 means Application Control). It also checks SQLite FTS5 and free
memory. Close other applications before an ingest; it prints elapsed time and peak memory, which
belong in `RESULTS.md` next to the profile.

Public documents (optional, for long real PDFs):

```powershell
uv run eka corpus fetch-public           # downloads to data/public, pins hashes
uv run eka ingest --profile lite --corpus corpus/synthetic --corpus data/public
```

### Smart App Control blocks the venv: verify Phase 1 in containers

Run these from the project folder, with Docker Desktop running and the `core` profile stopped.
They are meant to run one at a time.

```powershell
docker compose --profile verify run --rm --build verify      # ruff, mypy, pytest, doctor, corpus verify
docker compose --profile tools run --rm --build cli doctor
docker compose --profile tools run --rm cli corpus verify
docker compose --profile tools run --rm cli ingest --profile hashing --corpus corpus/synthetic
docker compose --profile tools run --rm cli ingest --profile lite --corpus corpus/synthetic
docker compose --profile tools run --rm cli query "How many days of annual leave do UK employees get?" --as bob
docker compose --profile tools run --rm cli query "Show me the Director salary band" --as gina
docker compose --profile tools run --rm cli status
```

### If native packages are blocked: run the CLI in a container

```powershell
docker compose --profile tools run --rm cli doctor
docker compose --profile tools run --rm cli ingest --profile lite --corpus corpus/synthetic
```

The container mounts `.\corpus` and `.\data`, has a 2 GiB cap, and should be run alone (stop the
`core` profile first). Do not turn off Smart App Control to work around this: it cannot be turned
back on without reinstalling Windows.

## 7. Evaluation harness (Phase 2), through Docker

```powershell
# one-off: rebuild the image so it contains the eval commands
docker compose --profile tools build cli
docker compose --profile verify run --rm --build verify            # all checks
docker compose --profile tools run --rm cli eval build-golden      # only if the golden set changes
docker compose --profile tools run --rm cli eval retrieval --profile lite --split dev
docker compose --profile tools run --rm cli eval compare data/evals/runs/<run-a>.json data/evals/runs/<run-b>.json
docker compose --profile tools run --rm cli eval thresholds data/evals/runs/<baseline-run>.json
docker compose --profile tools run --rm cli eval gate --profile lite
docker compose --profile tools run --rm cli eval results-entry data/evals/runs/<run>.json --append
```

Recording LLM calls (free-tier keys, one provider per role; see `config/llm.yaml` and ADR-018):

1. Create a Gemini key (Google AI Studio) and a Groq key (Groq console). Confirm the model ids and
   daily limits shown there and edit `config/llm.yaml` if they differ.
2. Put `EKA_GEMINI_API_KEY=...` and `EKA_GROQ_API_KEY=...` in `.env` (git-ignored).
3. `docker compose --profile tools run --rm cli eval generation --profile lite --mode record`
   stops cleanly when the daily budget or a 429 is hit; run the same command again to resume.
4. Commit `evals/cassettes/llm.jsonl`. After that `--mode replay` (the default) needs no keys.

Judge calibration: finish the 30-case labelling, then
`eka eval calibration-report --labels ... --key ...`, then
`eka eval grading-sheet <generation-run> --key ...`, grade the answers, and run
`eka eval calibration-report ... --run <generation-run> --grades <graded csv>`.

## 8. Hybrid retrieval and the ablation (Phase 3), through Docker

Rebuild the image, then re-ingest once: the keyword index is new, so the first ingest after
upgrading re-indexes every document (about 40 seconds on LITE).

```powershell
docker compose --profile tools build cli
docker compose --profile tools run --rm cli ingest --profile lite --corpus corpus/synthetic
docker compose --profile tools run --rm cli status --profile lite
docker compose --profile tools run --rm cli eval ablate --profile lite
```

`status` should show `keyword_chunks` equal to `chunks` (286). `ablate` runs five configurations on the
dev split, lightest first, and prints each against the dense baseline. Add `--append-results` to log
each run in `RESULTS.md`. Peak memory is cumulative inside one run, which is why they go lightest first.

Try one by hand:

```powershell
docker compose --profile tools run --rm cli query "How many days of annual leave do UK employees get?" --as bob --retriever hybrid-rerank
```

After you choose a retriever, regenerate the CI floors for it (`eval thresholds <run>`) and tell me,
so the default and the gate change together.

## 9. Golden v2 and the failing-case list (ADR-020)

```powershell
docker compose --profile tools build cli
docker compose --profile tools run --rm cli eval ablate --profile lite --append-results
docker compose --profile tools run --rm cli eval failures data/evals/runs/<dense-run>.json data/evals/runs/<bm25-run>.json data/evals/runs/<hybrid-run>.json --metric recall@5
docker compose --profile tools run --rm cli eval failures data/evals/runs/<dense-run>.json data/evals/runs/<bm25-run>.json --metric distractor@5
```

`ablate` now defaults to golden v2, so its runs are not comparable with the v1 runs already in
`RESULTS.md`; the two golden hashes are recorded with every entry. Run records now carry the git
commit, because the container can see `.git` read-only.

## 10. Make hybrid the default and regenerate the CI floors

The default retriever is now `hybrid`. The CI gate checks `evals/thresholds.json`, which must be for the
same retriever and golden set, so regenerate it from the hybrid run on golden v2 and commit it with the
code. Use the file names `ablate` printed (the ones below are from the 2026-12-05 run):

```powershell
docker compose --profile tools run --rm cli eval strata data/evals/runs/retrieval-lite-dev-20261205-164954-27600bd202.json data/evals/runs/retrieval-lite-dev-20261205-164956-674932f14e.json data/evals/runs/retrieval-lite-dev-20261205-165015-7a2aec1b51.json --metric recall@5
docker compose --profile tools run --rm cli eval compare data/evals/runs/retrieval-lite-dev-20261205-164956-674932f14e.json data/evals/runs/retrieval-lite-dev-20261205-165015-7a2aec1b51.json
docker compose --profile tools run --rm cli eval failures data/evals/runs/retrieval-lite-dev-20261205-164954-27600bd202.json data/evals/runs/retrieval-lite-dev-20261205-164956-674932f14e.json data/evals/runs/retrieval-lite-dev-20261205-165015-7a2aec1b51.json --metric distractor@5
docker compose --profile tools run --rm cli eval thresholds data/evals/runs/retrieval-lite-dev-20261205-165015-7a2aec1b51.json
docker compose --profile tools run --rm cli eval gate --profile lite
```

The gate should pass. Commit `evals/thresholds.json` in the same commit as the code change.

## 11. Calibrate the refusal threshold and try grounded generation (Phase 4, step 4c)

Retrieval now ranks near-tied chunks reproducibly and records the best dense similarity per case, so
make a fresh LITE run before calibrating (older run files do not have the scores). One command per
line, in order:

```powershell
docker compose --profile verify run --rm --build verify
docker compose --profile tools build cli
docker compose --profile tools run --rm cli eval gate --profile lite
docker compose --profile tools run --rm cli eval retrieval --profile lite --split dev
docker compose --profile tools run --rm cli eval calibrate-refusal data/evals/runs/<the run file the previous command printed>.json
```

The last command writes `evals/refusal_threshold.json` and prints the threshold, the over-refusal rate
on answerable dev cases (target 5% or less) and the correct-refusal rate on cases that should be
refused, each with an interval. Paste that output. Commit the file: the CI gate then also fails if the
embedder or golden set ever changes without a recalibration.

With model keys set (section 7), a small live smoke run of the new grounded generator:

```powershell
docker compose --profile tools run --rm cli eval generation --profile lite --mode record --limit 20
```

Without keys, everything above except this last command works.
