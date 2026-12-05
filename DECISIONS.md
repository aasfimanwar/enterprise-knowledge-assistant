# Decisions (ADRs)

Status values: **Accepted** (decided by Aasfi), **Proposed** (needs approval at a phase gate),
**Needs decision** (deviates from the original brief, so it is asked first). Phase 6 will add the
replacement-choice record for ADR-009.
Each ADR ends with a one-line "Defend it" for interviews.

---

## ADR-001: Vector store is Pinecone Starter behind a `VectorStore` interface
Status: Accepted. Date: 2026-11-15.

**Context.** A managed vector database is wanted for the portfolio, at $0, on an 8 GB machine.
Starter limits as listed by third-party directories in Nov 2026: 2 GB storage, 1M read units and
2M write units per month, 5 indexes, 100 namespaces per index, AWS us-east-1 only. Confirm at signup.

**Decision.** Pinecone Starter is the store of record for demos and manual runs. A local adapter
serves CI and fast evals. The choice between Qdrant local mode and Chroma persistent is made in
a Phase 1 ADR on: payload filtering on ACL lists, memory on 8 GB, filter parity with Pinecone.
Quota guards and graceful 429 handling are required.

**Rejected.** pgvector (needs a Postgres service inside the memory budget); Pinecone-only (no
offline or deterministic CI, quota-bound); Azure AI Search (outside the vendor-neutral $0 brief;
possible later adapter).

**Consequences.** Upserts are eventually consistent, so tests need wait-until-visible. A vector
index has one fixed dimension, so each model profile needs its own index. Per-run namespaces need
cleanup because of the namespace cap. Operational state lives elsewhere (ADR-003).

Update (Phase 1): the local adapter is Qdrant's embedded mode, see ADR-011.

Defend it: the interface plus a local adapter keeps CI free and deterministic and makes the
vendor choice reversible.

---

## ADR-002: Local embeddings, pinned and enforced
Status: Accepted. Date: 2026-11-15.

**Decision.** `BAAI/bge-small-en-v1.5` (384-d) for LITE; `BAAI/bge-base-en-v1.5` (768-d) for FULL
as an ablation. Model name and version are stored in index metadata. Queries and documents must use
the same model; the system refuses to query an index built with a different embedder.

**Rejected.** Hosted embedding APIs (free-tier quotas, silent model updates, data leaves the
machine); larger local models (RAM).

Defend it: mixing embedders silently corrupts retrieval, so the guard is enforced in code.

---

## ADR-003: SQLite for BM25 keyword search and operational state
Status: Accepted (approved 2026-11-16). Date: 2026-11-15.

**Decision.** SQLite FTS5 provides BM25 keyword search. The same database layer holds sync state,
the dead-letter queue and the audit log. ACL and metadata predicates sit in the same SQL query as
the keyword match, so filtering happens before ranking.

**Rejected.** `bm25s` (in-memory, ACL filtering must be bolted on and the index rebuilt in RAM; kept
as an ablation candidate); Postgres (a service inside the 3 GB budget); Elasticsearch/OpenSearch (RAM).

**Open check.** Confirm FTS5 is compiled into the Python SQLite build on the Windows laptop.
`eka doctor` now runs this check (creates an FTS5 table and calls `bm25()`). It passes in the
authoring environment (SQLite 3.45.1); the result on the laptop is still to be confirmed.

**Consequences.** Single-writer concurrency is fine for dev; a production deployment would move
operational state to Postgres.

Defend it: one dependency-free store with query-time ACL predicates fits the hardware and the threat model.

---

## ADR-004: LITE and FULL profiles and a hard memory budget
Status: Accepted. Date: 2026-11-15.

**Context.** The dev machine has 8 GB installed (about 5.7 GB usable) and no GPU.

**Decision.** Docker/WSL2 capped near 3 GB. LITE (bge-small + MiniLM cross-encoder) is the dev
default and the live-demo profile. FULL (bge-base + bge-reranker-base) runs alone with other
services stopped. Compose profiles start only what a phase needs, one connector at a time.
`mem_limit` on every service, ports bound to localhost, and the budget checked by a test. Ollama is
off by default. Evals run sequentially. Peak memory per phase goes in `RESULTS.md`; LITE and FULL
results are reported in separate tables.

**Rejected.** A single profile (cannot produce honest FULL reference numbers); self-hosted
Langfuse (see ADR-008).

Defend it: the constraint is enforced by a failing test, not by convention.

---

## ADR-005: LLM providers, judge separation and record/replay
Status: Accepted. Date: 2026-11-15.

**Decision.** One provider interface. Gemini free tier generates, Groq is the second provider,
Ollama is optional and off by default, Claude and Azure OpenAI are stubs. The judge model comes
from a different family than the generator. LLM calls are recorded and replayed (VCR-style); live
calls happen only in manual runs, with a requests-per-day budget tracker. The tracker reads limits
from config, because published free-tier limits vary by source and by project.

**Rejected.** Paid keys (violates the $0 rule); a judge from the generator's own family
(self-preference bias).

Defend it: free tiers are rate-limited and may train on prompts, so replay plus synthetic data
keeps CI deterministic and safe.

---

## ADR-006: Evaluation protocol and CI gating
Status: Accepted. Date: 2026-11-15.

**Decision.**
- Stratified dev/test split by case tag (about 70/30). The test set is locked until the final
  report; nothing is tuned on it.
- Paired bootstrap for ablation comparisons. Confidence intervals are reported; differences whose
  intervals overlap are not claimed.
- CI gates retrieval, cache and ACL-leak metrics live and deterministically (pinned embedder,
  local vector adapter).
- Generation metrics are gated on replay only. Each recorded call is keyed by a hash of the full
  request (model, parameters, messages including retrieved context). A hash miss fails CI with
  "re-record required"; CI never makes a silent live call. Re-record locally, commit the recordings.
- Thresholds come from the lower bound of the baseline confidence interval.
- Pinecone parity runs stay manual.

**Rejected.** Gating generation metrics live in CI (free-tier quotas, nondeterminism).

Defend it: a regression gate that depends on a flaky external API is worse than none.

---

## ADR-007: Tooling and repository conventions
Status: Accepted (approved 2026-11-16). Date: 2026-11-15.

**Decision.** `uv` with a committed lockfile (version pinned in CI and Docker), `ruff` for lint and
format including the bandit-style `S` rules, `mypy --strict`, `pytest`, `pre-commit` with gitleaks
and conventional-commit checks, MIT licence. CI installs `uv` with pip rather than a third-party
action to keep moving parts down. GitHub Actions are pinned to version tags for now; pin to commit
SHAs in Phase 8.

**Rejected.** Poetry and pip-tools (slower or less reproducible for this size); black + flake8.

Defend it: reproducible installs and strict types are cheap now and expensive to retrofit.

---

## ADR-008: Observability backend
Status: Accepted. Date: 2026-11-15.

**Decision.** Instrument with OpenTelemetry and export to Langfuse Cloud free tier. Phoenix is an
optional local alternative. No self-hosted Langfuse.

**Rejected.** Self-hosted Langfuse (a multi-service stack beyond the memory budget).

Defend it: vendor-neutral instrumentation, with the backend swappable.

---

## ADR-009: S3-compatible dev store replaces MinIO
Status: Accepted (approved 2026-11-16; replacement product chosen in Phase 6). Date: 2026-11-15.

**Context.** The brief names a MinIO container. Reports indicate MinIO stopped publishing community
Docker images in October 2025 and later entered maintenance mode, with sources differing on its
repository status. Pulling `minio/minio` may fail, and alternatives carry their own maintenance risk.

**Decision.** MinIO is dropped from the brief. Do not add an S3 service until Phase 6. Choose then from SeaweedFS, Garage, S3Proxy
(filesystem backend) and RustFS, by: idle memory (core plus connector must stay within the 3 GiB
test), the S3 operations the connector needs (list, get, head, ETag), and maintenance activity.

---

---

## ADR-010: Local embeddings run on ONNX Runtime through fastembed
Status: Proposed. Date: 2026-11-23.

**Context.** ADR-002 fixes the models (bge-small, bge-base). The runtime is open: an 8 GB Windows
laptop with no GPU, where a PyTorch install is large and Windows may block native packages.

**Decision.** Use `fastembed`, which runs ONNX models on CPU without PyTorch and lists
`BAAI/bge-small-en-v1.5` and `BAAI/bge-base-en-v1.5` among its supported models. Vectors are
L2-normalised in our wrapper, so cosine and dot product agree. Models cache under `data/models/`.
An offline `HashingEmbedder` (word-hash bag of words) exists for tests and offline runs; it reports
`reportable = False` and the Phase 2 harness must refuse to log results made with it.

**Rejected.** `sentence-transformers` with PyTorch (much larger install and memory); raw
`onnxruntime` plus `tokenizers` (we would re-implement pooling and normalisation).

**Consequences.** Not yet run against the real model in the authoring environment (no model
download there); the first real run is on the dev laptop (`eka ingest --profile lite`), and an
opt-in test covers it (`EKA_RUN_MODEL_TESTS=1`). The LITE reranker id in `config/profiles/lite.yaml`
(`cross-encoder/ms-marco-MiniLM-L-6-v2`) will need fastembed's own id for that model, and whether
`BAAI/bge-reranker-base` is supported must be verified in Phase 3.

Defend it: the lightest runtime that still gives the specified models, with the offline stand-in
fenced off from any reported number.

---

## ADR-011: The local vector adapter is Qdrant's embedded mode
Status: Proposed. Date: 2026-11-23.

**Context.** ADR-001 left "Qdrant or Chroma" open, to be decided on ACL-list filtering, memory on
8 GB and filter parity with Pinecone.

**Decision.** `QdrantLocalStore` uses `qdrant-client` in embedded mode (in memory for tests, on disk
for `data/index/<profile>`). ACLs are stored as a list payload `acl_principals` and filtered with
`MatchAny`; this was tested with list-valued payloads, public documents, user and group principals.
`is_current` is a boolean payload flipped by `set_current`. An index records its embedder in
`eka_index.json` and refuses a different model or dimension.

**Rejected.** Chroma persistent: not evaluated beyond its larger dependency set.

**Consequences.** Qdrant documents embedded mode for development and testing; search is exact and
the collection sits in memory, fine at this size. One process holds a file lock on an index folder.
Pinecone filter semantics (`$in` on list metadata) must be checked against this in the Phase 4
parity test.

Defend it: pure-Python client, on-disk, real payload filters, and the same API as the server.

---

## ADR-012: Chunking, version handling and duplicate handling
Status: Proposed. Date: 2026-11-23.

**Decision.**
- Four strategies (`fixed`, `recursive`, `structure`, `parent_child`), sized in **words**, so every
  strategy is compared in one unit. Default: recursive, 180 words, 30 overlap; parents 600 words.
  Headings stay in the text for `recursive` and move to the heading path for `structure`; an
  optional contextual header prepends title and path to the embedded text. Tables are kept whole and,
  when too big, split by rows with the header repeated.
- Citation locators are page or slide ranges when known, otherwise the heading path.
- Within a (series, region) the document with the latest effective date is current. Older ones stay
  indexed, are flagged `is_current = false`, and are hidden by default (`--include-superseded`
  shows them). Region variants never supersede each other.
- Near-duplicates are **recorded, not dropped**: document-level SimHash with distance at most 3.
  Copies can carry different ACLs, so collapsing happens at query time, after access filtering.

**Measured.** On the synthetic corpus the threshold flags 5 of 8 planted copies with no false
positives; the closest pair of legitimately different documents (UK versus US policy, current versus
archived) is at distance 5, so any looser threshold would mislabel real variants. Phase 3 will
collapse identical chunks per user instead.

**Rejected.** Dropping duplicates at ingestion (leaks or hides content across ACLs); a looser
threshold (false positives).

Defend it: the unit, the defaults and the dedupe rule are all explicit, tested and ablatable.

---

## ADR-013: Parsers: standard library, `pypdf` and `defusedxml`
Status: Proposed. Date: 2026-11-23.

**Decision.** DOCX and PPTX are read from their zip packages with `defusedxml`; PDF with `pypdf`;
HTML with `html.parser`; Markdown and text by hand. No native XML dependency. Hidden content is not
indexed: DOCX hidden runs, HTML elements with `hidden` or `display:none`, and Markdown or HTML
comments. PPTX speaker notes are indexed (a realistic injection route). Archive members over 50 MB
and PDFs over 2,000 pages are rejected; entity-expansion XML is rejected. A PDF header/footer stripper
removes short lines that repeat, ignoring digits, on at least 40% of pages of a document with four
or more pages.

**Known limits.** DOCX headers, footers, comments and tracked changes; PPTX charts and images; list
numbering defined in a style rather than on the paragraph; scanned PDFs (no OCR); PDF tables and
headings are not recovered.

**Rejected.** `python-docx` and `python-pptx` (native `lxml` dependency, more to go wrong on a
locked-down Windows machine); heavyweight document-AI toolkits.

Defend it: small, auditable, hostile-input-aware, and tested against real Office files.

---

## ADR-014: The corpus is generated, committed, and fenced from retrieval logic
Status: Proposed. Date: 2026-11-23.

**Decision.** A seeded generator writes the synthetic corpus and its ground truth; the output is
committed and a test fails if they drift. Writers are deterministic (no timestamps, stored zip
members). The manifest's `trap` field is authoring metadata and is never read by ingestion or
retrieval. Public PDFs are fetched locally with a pinned hash and never committed. PII redaction at
ingestion is **deferred to Phase 8**, where the phase table puts its tests; the planted personal
data stays indexed until then, so any answer that repeats it is expected, not a bug. Five handbooks
exist so that chunking has long documents to act on. Planted answers live in `corpus/ground_truth/`,
outside the folder the system ingests and the folder a person labelling blind would search.
See `docs/corpus.md` for limitations.

**Rejected.** Hand-written documents (not reproducible, no ground truth); an LLM-written corpus
(non-deterministic, free-tier quota, unknown provenance).

Defend it: every planted answer has known supporting documents and a known set of users who may
see them.

---

## ADR-015: A CLI container for machines that block native packages
Status: Proposed. Date: 2026-11-23.

**Context.** Windows Application Control blocked some pre-commit hook environments on the dev
laptop (WinError 4551). It may also block ML wheels such as `onnxruntime` or `tokenizers`.

**Decision.** `eka doctor` imports every native dependency and names the ones the operating system
blocks. A `tools` compose profile runs the same CLI in a Linux container
(`docker compose --profile tools run --rm cli ...`), with `./corpus` and `./data` mounted and a
2 GiB cap that the compose guardrail test checks.

**Rejected.** Turning off Smart App Control (it cannot be re-enabled without reinstalling Windows).

---

## ADR-016: Verification runs in a container when the host blocks native executables
Status: Proposed. Date: 2026-11-29.

**Context.** Smart App Control on the dev laptop blocks the venv's launchers and, after
`uv sync --all-extras`, `uv run python` itself (os error 4551), so `pytest`, `ruff` and `mypy` cannot
run natively. ADR-015 covers the `eka` CLI but not the dev toolchain.

**Decision.** `Dockerfile.verify` builds a Linux image with the dev group and the `ml` extra
(venv in `/opt/venv`). A `verify` compose profile mounts the repository at `/app` and runs
`ruff check`, `ruff format --check`, `mypy`, `pytest`, `eka doctor` and `eka corpus verify`: the same
checks as the CI `quality` job. 2 GiB cap, checked by the compose guardrail test.

**Rejected.** Turning off Smart App Control (cannot be re-enabled without reinstalling Windows);
adding dev dependencies to the production `Dockerfile` (larger runtime image).

---

## ADR-017: Golden set, metric definitions and the locked test split
Status: Proposed (approve at the Phase 2 gate). Date: 2026-11-29.

**Context.** ADR-006 fixes the protocol (stratified dev/test, locked test, paired bootstrap, CI
gates). It leaves open how cases are built and what each metric means on a corpus where one fact
appears in five documents.

**Decision.**
- `evals/golden_v1.jsonl` has 166 cases, derived by `eka eval build-golden` from the planted facts,
  plus one *access-denied* case per restricted fact (asked as `bob`, else `gina`). It is committed,
  byte-checked against the builder by a test, and its content hash is recorded with every run.
- Strata come from the case kind and tags (12 of them). The split is about 70/30 within each
  stratum, seeded; strata with fewer than three cases stay entirely in dev. The 30 calibration
  cases are always dev, so nothing the judge is tuned on can be in the test set.
- Retrieval metrics are computed on documents (chunks collapsed, first occurrence wins) from the
  top 10 chunks. **recall@k** is "any relevant document is in the top k" for facts repeated across
  documents, and "fraction of required documents found" for multi-hop and ambiguous cases. MRR@10,
  nDCG@10 (binary gain) and a distractor rate (a stale or conflicting document in the top 5) are
  also reported. Each is a mean over cases with a 95% bootstrap interval.
- **Access leaks** are checked against an oracle built from the manifest and the user directory,
  not from the index, and are a hard zero: every case, plus a sweep that asks each restricted
  question as every user who may not see it, with and without superseded documents.
- The test split refuses to run without `--unlock-test`; each use is appended to
  `evals/test_access.log`, which is committed.
- CI thresholds are the lower bound of the baseline run's interval (ADR-006). `eka eval thresholds`
  refuses runs made with the hashing stand-in. The gate also fails if the golden set changed since
  the thresholds were written.

**Rejected.** Recall as a fraction of all supporting documents (a correct system could not
score above about 0.2 when five documents repeat the fact); tuning the split by hand; letting the
index report its own leaks (a broken filter would report none).

**Consequences.** The planted facts are templated, so absolute numbers will look better than on
real documents. Strata of fewer than ten cases (ambiguous, conflict, expired, injection,
multi-hop, table lookup) cannot support a claimed difference; reports say so.

Defend it: the test set cannot leak into tuning, and the leak check does not trust the system
it is checking.

---

## ADR-018: Baseline generator, judge and the human grading pass
Status: Needs decision (adds scope beyond the Phase 2 line in the brief; see below).
Date: 2026-11-29.

**Context.** Generation metrics, a judge and a calibration report need real answers to score, but
the grounded generator (citations, calibrated refusal threshold, versioned prompts) belongs to
Phase 3. A judge also cannot be called calibrated from the 30 labelling cases alone: those labels
describe *references*, not the system's *answers*.

**Decision (proposed).**
1. `generation/baseline.py` is a deliberately plain generator (prompt `baseline-v0`: answer only
   from numbered passages, cite `[n]`, reply `NOT_ENOUGH_EVIDENCE` when unsupported). Phase 3
   replaces it. Refusal, exact-value match and citation precision are checked in code; the LLM
   judge (`judge-v0`) scores faithfulness, relevance and correctness only for answers actually
   given.
2. Provider and model ids live in `config/llm.yaml`, are placeholders until confirmed in the
   provider consoles, and the judge family is checked to differ from the generator's in code.
   Daily request limits come from the same file.
3. Calls go through one cassette (`evals/cassettes/llm.jsonl`) keyed by a hash of model,
   parameters and messages including retrieved context. Replay is the default; a miss fails with
   "re-record required". Keys are read from `EKA_GEMINI_API_KEY` and `EKA_GROQ_API_KEY` and never
   written to a cassette (tested).
4. Calibration has two parts. Golden-vs-human uses the labelling sheet already planned. Judge-vs-
   human needs a **second, shorter pass**: after labelling, grade the system's 30 answers
   (`eka eval grading-sheet`, about 30 to 45 minutes). Until that is done, every generation entry
   says the judge is NOT calibrated.
5. No CI floors on generation metrics yet. The CI replay run fails on any hash miss, but a numeric
   floor from an uncalibrated judge would gate on noise; floors are added after calibration.

**Rejected.** Waiting for Phase 3 before building any generation metrics (leaves the judge and
record/replay untested until late); calling the judge calibrated from reference labels alone; a
paid judge (violates the $0 rule).

**Consequences.** The grading pass is extra human time. Free-tier quotas are slow: about 115 dev
cases need roughly 115 generator calls and up to as many judge calls, so a first recording may take
more than one day (the budget tracker stops cleanly and a rerun resumes from the cassette).

Defend it: a metric nobody has checked against a person is a guess with a decimal point.

---

## ADR-019: Hybrid retrieval, fusion, duplicate collapse and the reranker
Status: Proposed (approve at the Phase 3 gate, after the LITE ablation run). Date: 2026-11-30.

**Context.** ADR-003 chose SQLite FTS5 for BM25, but Phase 1 only checked that FTS5 works
(`eka doctor`); no keyword index was built. ADR-010 left open whether `BAAI/bge-reranker-base`
exists in fastembed, and ADR-012 deferred duplicate collapse to this phase.

**Decision.**
- **Keyword index.** An FTS5 table (`porter unicode61`) and a payload table live in the same state
  database, written in the same transaction as the chunk rows, and removed when a document is edited
  or deleted. Access, currency and department predicates are in the SQL statement that runs the
  match, so they apply before ranking and limiting. The query is every non-stopword term quoted and
  joined with OR (quoting makes hostile text inert; BM25 lets rare terms dominate). `ingest` schema
  version 2 re-indexes every document once, so an existing index upgrades itself; querying a stale
  index fails with an instruction instead of returning nothing.
- **Fusion.** Reciprocal rank fusion, score = sum of 1/(60 + rank), over the top 30 of each first
  stage. The constant is the one from the RRF paper and is deliberately not tuned on dev; it is
  recorded with every run so it can be ablated later.
- **Duplicates.** After access filtering and before truncation, chunks with identical normalised
  text collapse to the best-ranked one, so copies never fill slots and a copy the caller cannot see
  never hides one they can. Documents are not deduplicated at ingestion (ADR-012).
- **Reranker.** A cross-encoder rescored the top 20 fused chunks on chunk text alone. LITE is
  `Xenova/ms-marco-MiniLM-L-6-v2` (the fastembed id for the model ADR-004 named; the profile file
  had a Hugging Face id fastembed does not use). FULL is `BAAI/bge-reranker-base`; fastembed
  lists it, which closes the ADR-010 check.
- **Ablation protocol.** `eka eval ablate` runs `dense`, `bm25`, `hybrid`, `hybrid-nocollapse` and
  `hybrid-rerank` on the dev split, lightest first, and compares each with the dense baseline using
  the paired bootstrap. Every configuration must also show zero access leaks. The default
  retriever stays `dense` until a LITE ablation shows a winner; choosing one is a recorded decision
  that regenerates thresholds. The CI gate refuses thresholds written for a different retriever.

**Rejected.** Tuning the RRF constant or pool size on dev before reporting (it spends the dev split
and a 115-case set cannot support the extra comparisons); learned fusion weights; `bm25s` (ADR-003
kept it only as a candidate); expanding hits to their parent chunks (not in the Phase 3 brief).

**Consequences.** The corpus is templated, so BM25 is likely to look better than it would on
real prose; the ablation says how this system behaves, not how hybrid search behaves in general. The
reranker adds model memory and tens to hundreds of milliseconds on CPU; both are measured and
recorded per stage, not assumed.

**Measured outcome (LITE, golden v1, 115 dev cases, 2026-11-30).** All four non-dense configurations
beat dense on most metrics with intervals that exclude zero, and every configuration had zero access
leaks. BM25, hybrid and hybrid+rerank are not distinguishable from each other (every paired
interval crosses zero; for example hybrid against BM25 on MRR@10 is -0.029 [-0.064, +0.003]). The
reranker added about 1.9 s at p95 and about 540 MiB for no demonstrated gain, so it stays optional.
Duplicate collapse changed no retrieval metric. The stale-or-conflicting rate was 0.167 in every
configuration. The default stayed `dense` until golden v2 (ADR-020) could separate the others.

**Measured outcome on golden v2 (LITE, 157 dev cases, 2026-12-05).** With the paraphrases included,
BM25's advantage over dense shrank to recall@1 only (MRR@10 and nDCG@10 became "no claim"), while
hybrid improved recall@1 (+0.139), MRR@10 (+0.078) and nDCG@10 (+0.045) with intervals that exclude
zero. Hybrid+rerank improved the same three but added about 2.3 s at p95 and about 510 MiB. Zero access
leaks in every configuration; the stale-or-conflicting rate stayed identical across all five
(0.114). **Decision: the default retriever is `hybrid` (no reranker).** The paired hybrid-against-BM25
comparison is not yet part of this record. Reversible: `--retriever` selects any configuration, and
the CI gate checks thresholds against the retriever it runs.

Defend it: every stage is filtered by access before it ranks, every choice is recorded with the run,
and nothing is called better without an interval that excludes zero.

---

## ADR-020: Golden v2, a paraphrase stratum, and failure listing
Status: Proposed (approve at the Phase 3 gate). Date: 2026-11-30.

**Context.** The ablation could not separate BM25 from hybrid retrieval. The questions in golden v1
reuse the documents' own wording, which favours keyword matching and says nothing about whether
semantic retrieval earns its cost. The same four cases may also be defeating every configuration.

**Decision.**
- `evals/golden_v2.jsonl` is golden v1 plus 56 *paraphrase* cases: hand-written rewordings of
  answerable, table and version-conflict questions (`evals/paraphrases.jsonl`), for example "annual
  leave" asked as "paid time off". Evidence, expected value and distractors are copied from the
  source case; only the question changes. The paraphrases were written to avoid the documents'
  vocabulary and are reviewed by the project owner before use.
- Each paraphrase inherits the split of its source, so a reworded dev question can never carry a
  test question's evidence into tuning. Tests check each is a real rewording (content-word overlap
  at most 0.4), never contains the answer, and points at an eligible source case.
- Golden v1 stays in the repository unchanged (its hash is asserted by a test) so every earlier run
  remains reproducible. All 166 v1 cases keep their text and split in v2.
- The CI gate stays pinned to golden v1 and the dense thresholds until a default retriever is chosen
  on golden v2; then thresholds are regenerated once and the pin is removed.
- `eka eval failures` lists the cases a metric fails in every run (or any run), with the question,
  the evidence and what each retriever returned, so a shared failure is visible instead of inferred.

**Rejected.** An automatic synonym substitution (brittle and hard to review); model-written
paraphrases (the generator and judge are not calibrated yet and the cassette is empty); adding the
recency or authority tie-break before the failing cases are seen.

**Outcome.** It did what it was built for: the keyword advantage that golden v1 showed did not
survive reworded questions. See the v2 outcome in ADR-019.

**Consequences.** The paraphrases are written by the same author as the corpus, so they test
vocabulary mismatch, not every kind of rewording. 56 cases make the paraphrase stratum large enough
for a paired comparison, but not for per-department claims.

Defend it: the test that decides between keyword and semantic retrieval is the one the first golden
set could not run.

---

## Planned ADRs

Phase 3: reranker model ids and top-k, chunk-level collapse of duplicates, RRF constant.
Phase 4: auth issuer (Dex or built-in), Pinecone ACL filter schema.
Phase 5: semantic-cache threshold and invalidation design.
Phase 6: S3-compatible store replacing MinIO, SMB and SFTP images, Graph contract-test schemas.
Phase 9: free demo host.
