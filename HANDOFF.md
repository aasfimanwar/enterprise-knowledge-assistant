# Handoff: Enterprise Knowledge Assistant

Written 2026-12-14 at the end of a long working session, so a fresh conversation can continue
without the history. This file is committed; the repository is the source of truth.

## What this is

A portfolio-grade retrieval-augmented question-answering system for a fictional company, built one
phase at a time with an AI pair programmer. The point is not the demo, it is the engineering: access
control that cannot leak, an evaluation protocol that does not fool itself, and every decision written
down. Read `README.md` (phase table), `DECISIONS.md` (ADR-001 to 024), `docs/architecture.md`,
`docs/phase4-plan.md`, `evals/README.md` and `LEARNINGS.md` before changing anything.

## Constraints that shape every choice

- **$0.** Free tiers only (Gemini and Groq for models, Pinecone Starter for the demo vector store).
- **8 GB laptop, 3 GB WSL cap.** LITE profile (bge-small, MiniLM reranker) is the dev default; FULL
  is separate and results are never mixed (ADR-004).
- **Windows Smart App Control is ON and cannot be turned off.** Native executables from the venv are
  blocked. Everything runs in Docker (ADR-015, ADR-016). Do not suggest running Python natively.
- **Evaluation protocol (ADR-006, 017, 020).** Dev/test split with the test split locked (needs
  `--unlock-test`, logged); intervals are bootstrap 95%; a difference is only claimed when a paired
  interval excludes zero; thresholds are lower bounds of baseline intervals; stand-in embedders
  (`hashing`) never enter `RESULTS.md` or set thresholds; CI never calls a model (record/replay).
- **Scope rule.** Phases are approved one at a time. Anything outside the phase line is asked first
  and logged as an ADR. ADR statuses: Accepted, Proposed, Needs decision.

## How we work

- Code is built in a sandbox and delivered as zip patches that the owner extracts over the project
  folder, then verifies with the verify container, then commits. Tests are written with or before
  the code. Report only what was run; say what could not be run (the sandbox has no Docker, no
  Hugging Face, no model APIs, no Pinecone).
- **PowerShell, one command per line.** Never give a command containing a placeholder: the owner has
  pasted placeholders literally three times. Always use real file names (run files are printed by
  the command that makes them).
- Commits use Conventional Commits; pre-commit runs ruff, a secrets scan (gitleaks) and checks. If a
  hook reformats a file, `git add -A` and commit again. Do not use `--no-verify` for a secrets
  finding.
- Never ask the owner to paste a key into chat.

## State at handoff

| Phase | Status |
|---|---|
| 0 Architecture, ADRs, CI | Done |
| 1 Synthetic corpus, ingestion, local index | Done |
| 2 Evaluation harness | Code done. **Open (needs the owner):** record generation, label 30 cases, grading pass, judge calibration |
| 3 Hybrid retrieval | Done. Default retriever `hybrid` (no reranker), floors committed |
| 4 API, auth, ACL, Pinecone | 4a auth, 4b query API, 4c generation and streaming: done and verified (457 tests pass in the verify container, last commit `c5828b6`). 4d Pinecone adapter built and tested offline, manual parity run pending (`docs/pinecone-parity.md`). 4e `api` + Redis in compose and the CI smoke built (first CI run pending). |
| 5 Semantic cache | Built, ADR-025. Calibrated: no safe threshold exists with bge-small (0 of 42 paraphrases), so no threshold file is committed and the cache is exact-match only |
| 6 Connectors | Built, ADR-026: SharePoint (Graph, mock server), S3 (SeaweedFS), SFTP, SMB. Listed 208 documents from all four test servers in compose (2026-12-19). **Open:** the manual `connectors` workflow has never run; no live SharePoint tenant |
| 7 Observability | Built, ADR-027: hash-chained audit trail, metrics, tracing to Langfuse, shadow cost, `eka loadtest`. **Open:** run `eka loadtest` against the lite service and record the figures in RESULTS.md |
| 8 Security | Built, ADR-028: sanitiser measured on the planted traps, answer cleaner, headers, pinned actions, weekly audit. Re-run on the sanitised lite index: MRR@10 0.924, recall@5 0.960, leaks 0 (above floors). **Open:** append both runs to RESULTS.md |
| 9 Delivery | Built, ADR-029 **proposed**: `deploy/`, offline-signed demo tokens. Nothing deployed. **Needs you:** host, domain, which users get tokens |
| 10 Documentation | Done: README, architecture sections 9 to 14, `docs/decisions.md`, `docs/interview-notes.md`, `docs/security.md`, `docs/deploy.md` |

Key numbers (LITE, golden v2, dev split of 157 cases, all in `RESULTS.md`): hybrid recall@5 0.967,
MRR@10 0.932, nDCG@10 0.874, recall@1 0.898, zero access leaks across 78 deny-sweep queries,
p95 about 100 ms, peak 338 MiB. CI floors (`evals/thresholds.json`) are for hybrid on golden v2.
Refusal threshold (`evals/refusal_threshold.json`): 0.6877 on best dense cosine; over-refusal on
answerable dev cases 0.044 [0.015, 0.080]; **only 0.500 [0.300, 0.700] of should-refuse cases are caught
before the model**, so the model's own refusal matters and is not yet measured.

## Immediate next steps, in order

1. **Model ids.** The first live smoke run failed: Gemini returned 404 for `gemini-2.5-flash` ("no
   longer available to new users", suggesting `gemini-3.5-flash-lite`). `config/llm.yaml` now uses
   that id. The judge is now `openai/gpt-oss-120b` (the old Groq Llama id was shut down on
   2026-08-16) and is untested; check the Groq console if it fails. Daily limits in the file are placeholders: set them below what the consoles show.
2. **Keys.** The owner has created Gemini and Groq keys. They go in a git-ignored `.env` as
   `EKA_GEMINI_API_KEY` and `EKA_GROQ_API_KEY` (Docker passes them through). If the container does not
   see them, set them in the PowerShell session instead.
3. **Smoke test, then record.**
   `docker compose --profile tools run --rm cli eval generation --profile lite --mode record --limit 3`
   then the same without `--limit` (it stops at the daily budget; re-running resumes from the
   recordings). Commit `evals/cassettes/llm.jsonl` afterwards: the CI replay step turns on when it exists.
4. **Judge calibration.** The owner labels the 30 calibration cases (`eka corpus calibration-sheet`
   output; do not open the key file), then `eka eval calibration-report`, then `eka eval grading-sheet`,
   grade, and run the report again with `--run` and `--grades`. Until then every generation result must
   say the judge is not calibrated. ADR-018 still needs the owner's decision.
5. **Pinecone parity run (manual).** Follow `docs/pinecone-parity.md` and record the result in
   `RESULTS.md`. The adapter is built against API version `2026-04`; see ADR-023 "As built".
6. **CI state (read from GitHub on 2026-12-24).** `ci` is green on `3efb049`: all five jobs, including
   the one-command start (API and Redis in compose) and the LITE retrieval and leak gate. The weekly
   `dependency audit` was failing because two advisories appeared after the first scan: `pypdf`
   7.1.1 (fixed by upgrading to 7.4.2) and `pillow` 13.0.0 (no fix exists; accepted in
   `docs/security.md` with a review date, guarded by tests). The manual `connectors` workflow has
   not been run yet (Actions tab, run workflow).
7. **Smoke-run findings.** Answers cite as `[1, 2]`; the parser now reads that. The three ambiguous
   cases get no US documents from retrieval, so they answer one region only. Do not tune on three cases.

## Known issues and watch-list

- Four conflict cases (NDA term, password rotation, London hotel cap, visitor pre-registration) fail
  `distractor@5` in every retriever: an informal guide that is not superseded ranks beside the
  policy. ADR-024 handles it at generation (disclose both values). If the recorded run shows it does
  not, the next option is an authority tier at ingestion; do not tune retrieval on those four cases.
- Multi-hop (n=4) and ambiguous (n=3) are weak and too small to claim anything.
- Dense retrieval ranks on scores rounded to 5 places with ties broken by chunk id (float noise had
  made replay miss). Do not remove that.
- A value can sit in two documents with different access lists; leak tests check the document a chunk
  came from, not the text.
- A request with invalid JSON gets 422 before the token is checked (framework ordering).
- Personal data inside documents a user may read is Phase 8 (redaction); the leak tests do not cover it.
- Token counts are not reported for streamed answers; first-token time is.

## Layout

`src/eka/`: `ingestion/` (parsers, chunking, pipeline, SQLite state and FTS5), `retrieval/` (dense,
BM25, hybrid, rerank, factory), `vectorstore/` (interface, Qdrant local, Pinecone, parity), `embedding/`, `generation/`
(baseline, grounded, prompts, threshold), `llm/` (clients, record/replay, budget, factory), `auth/`
(verifier, JWKS, dev issuer), `api/`, `evals/` (golden, metrics, runner, generation, judge, refusal,
calibration, failures, CLI). `evals/` holds the golden sets, paraphrases, thresholds, cassettes.
`corpus/` is generated and byte-checked; never edit it by hand.

## Commands (PowerShell, from the project folder, one per line)

```powershell
docker compose --profile verify run --rm --build verify
docker compose --profile tools build cli
docker compose --profile tools run --rm cli ingest --profile lite --corpus corpus/synthetic
docker compose --profile tools run --rm cli eval gate --profile lite
docker compose --profile tools run --rm cli eval retrieval --profile lite --split dev
docker compose --profile tools run --rm cli eval ablate --profile lite
docker compose --profile tools run --rm cli eval generation --profile lite --mode record --limit 3
```
