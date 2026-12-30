# Decisions (ADRs)

Status values: **Accepted** (decided by Aasfi), **Proposed** (needs approval at a phase gate),
**Needs decision** (deviates from the original brief, so it is asked first). ADR-026 records the
replacement choice for ADR-009.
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
Status: Accepted (approved at the Phase 1 gate, 2026-11-29). Date: 2026-11-23.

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
Status: Accepted (approved at the Phase 1 gate, 2026-11-29). Date: 2026-11-23.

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
Status: Accepted (approved at the Phase 1 gate, 2026-11-29). Date: 2026-11-23.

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
Status: Accepted (approved at the Phase 1 gate, 2026-11-29). Date: 2026-11-23.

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
Status: Accepted (approved at the Phase 1 gate, 2026-11-29). Date: 2026-11-23.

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
Status: Accepted (approved at the Phase 1 gate, 2026-11-29). Date: 2026-11-23.

**Context.** Windows Application Control blocked some pre-commit hook environments on the dev
laptop (WinError 4551). It may also block ML wheels such as `onnxruntime` or `tokenizers`.

**Decision.** `eka doctor` imports every native dependency and names the ones the operating system
blocks. A `tools` compose profile runs the same CLI in a Linux container
(`docker compose --profile tools run --rm cli ...`), with `./corpus` and `./data` mounted and a
2 GiB cap that the compose guardrail test checks.

**Rejected.** Turning off Smart App Control (it cannot be re-enabled without reinstalling Windows).

---

## ADR-016: Verification runs in a container when the host blocks native executables
Status: Accepted (approved at the Phase 1 gate, 2026-11-29). Date: 2026-11-29.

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
Phase 4, the query service (ADR-024). A judge also cannot be called calibrated from the 30 labelling cases alone: those labels
describe *references*, not the system's *answers*.

**Decision (proposed).**
1. `generation/baseline.py` is a deliberately plain generator (prompt `baseline-v0`: answer only
   from numbered passages, cite `[n]`, reply `NOT_ENOUGH_EVIDENCE` when unsupported). Phase 4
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
Status: Accepted (approved at the Phase 3 gate, 2026-12-05). Date: 2026-11-30.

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
Status: Accepted (approved at the Phase 3 gate, 2026-12-05). Date: 2026-11-30.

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

## ADR-021: Query service shape, limits and failure behaviour
Status: Accepted (approved at the start of Phase 4, 2026-12-05). Date: 2026-12-05.

**Context.** Phase 4 puts the retrieval and generation pipeline behind an authenticated HTTP API.
Everything before it ran from the command line as one trusted user.

**Decision.**
- **Endpoints.** `GET /healthz` (process is up), `GET /readyz` (index present, embedder matches the
  index), `GET /v1/whoami` (the principals derived from the caller's token), and `POST /v1/query`.
  Query returns server-sent events when the client sends `Accept: text/event-stream` and one JSON
  object otherwise. There is no anonymous access: a missing or invalid token is a 401.
- **Request.** `{question, top_k}` with the question at most 1,000 characters and `top_k` 1 to 10
  (default 5). Superseded documents are not reachable through the API; that switch stays CLI-only.
- **Response.** `answer`, `refused` and `refusal_reason`, `citations` (number, document id, uri,
  title, locator, version, whether current), `retrieval` (retriever name, chunks, duplicates collapsed),
  `usage`, `request_id`, and `versions` (index, prompt, generator model). Stream events are `meta`,
  `token`, then `done` carrying the full object, or `error`.
- **Limits.** A per-user token bucket held in memory (20 a minute, burst 5; Redis-backed in Phase 5),
  two concurrent generations, a 30 second request timeout, an 8 KB body.
- **Fail closed.** Auth failure is 401; the store or index being unavailable is 503; an exhausted
  model quota is 429 with `Retry-After`. The service never retries without the access filter, never
  falls back to another store, and never answers without evidence.
- **Audit.** One structured event per request on the `eka.audit` logger: request id, subject,
  SHA-256 of the question (not its text), retriever, chunk ids retrieved and shown, outcome, latency.
  `Authorization` headers are redacted everywhere. Export to a backend is Phase 7.
- **Process.** One uvicorn worker, so the embedder loads once (memory budget); CORS off unless an
  allowlist is configured; TLS is the host's job (Phase 9).

**Rejected.** Anonymous demo access; a `include_superseded` flag for callers (a privilege that
needs its own authorisation model); multiple workers (each loads the model, multiplying memory).

**Consequences.** One worker caps throughput; fine for a portfolio service, measured in Phase 7.

Defend it: the API exposes the minimum, fails closed on every dependency, and logs who saw what
without storing what they asked.

---

## ADR-022: Authentication is issuer-agnostic OIDC/JWT with a built-in dev issuer
Status: Accepted (approved at the start of Phase 4, 2026-12-05). Date: 2026-12-05.

**Context.** The Phase 4 line names OIDC. The decision left open is whether the dev and demo issuer
is Dex or something built in. Either way the API must not care which issuer minted the token.

**Decision.**
- **Verifier.** The API validates standard OIDC access tokens with PyJWT: signature against the
  issuer's JWKS, `iss`, `aud`, `exp`, `nbf`, with 30 seconds of leeway. Only `RS256` and `ES256` are
  accepted, so `none` and HMAC-key-confusion tokens are rejected. Keys come from the issuer's
  discovery document, are cached for 10 minutes, and are re-fetched at most once a minute when an
  unknown `kid` appears. `jku`, `x5u` and embedded keys in a token header are never followed. Tokens
  over 8 KB or with more than 200 groups are rejected.
- **Principals.** `sub` becomes `user:<sub>`, each `groups` entry becomes `group:<name>`, and `*`
  (public) is always added. A token without `groups` gets only its user and public access. The
  directory file is used by the dev issuer to mint tokens and by tests; the API reads the token.
- **Dev issuer.** `eka.auth.dev_issuer` serves discovery, JWKS and a `/token` endpoint that issues
  15 minute tokens for the directory users with a key generated at start. It is off unless
  `EKA_DEV_ISSUER=1` and says so on every response. It has no passwords: it exists for tests, local
  runs and a clearly labelled demo, not for protecting anything real.
- **Dex.** Documented as a swap-in with the same verifier settings, tried by hand, not run in CI.

**Rejected.** Dex as the only issuer now (an extra container that cannot run offline in CI, and one
more image on an 8 GB machine); a shared HS256 secret (no rotation, and the verifier could not stay
issuer-agnostic); cookie sessions (the client is a service or an SSE consumer).

**Consequences.** A revoked group membership lasts until the token expires (15 minutes in dev);
real deployments shorten it or add token introspection. `cryptography` is a native wheel, so it runs
in the containers on the Smart App Control laptop, like `onnxruntime`.

Defend it: the verifier is tested against hostile tokens, and nothing in it knows which issuer it is
talking to.

---

## ADR-023: Pinecone adapter, ACL filter schema and quota guards
Status: Accepted (approved at the start of Phase 4, 2026-12-05). Date: 2026-12-05.

**Context.** ADR-001 made Pinecone Starter the store of record for demos and ADR-011 deferred
filter parity to this phase. Pinecone's docs (checked 2026-12-05) say a metadata field may hold a
list of strings, that a filter on a list field matches when any element satisfies it, that `$in`
takes up to 10,000 values, that a record holds up to 40 KB of metadata, and that `$ne` and `$nin`
exclude a record when any of its values matches.

**Decision.**
- **Adapter.** `PineconeStore` over the REST data plane with an injectable transport, as the LLM
  clients do (no SDK), the API version pinned in config and confirmed against the live docs when
  it is built. One serverless index per profile dimension; the namespace is the environment
  (`demo`, `manual`). CI never uses Pinecone.
- **Metadata is for filtering only.** Each record carries `acl_principals` (list of strings),
  `is_current` (boolean), `department` and `doc_id`. Text, title, uri and locator are *not* stored
  there: the retriever fetches them from the SQLite `chunk_payloads` table by chunk id, so everything a
  user sees comes from our own store, and the 40 KB limit never matters. Qdrant keeps its full
  payload; the retriever hydrates only when a hit lacks text.
- **Filter.** `{"$and": [{"acl_principals": {"$in": [principals]}}, {"is_current": {"$eq": true}}]}`
  plus an optional `department` `$in`. Access filters use `$in` only, never `$ne` or `$nin`, and a
  test asserts the request body contains no negative operator.
- **Parity.** A manual run replays the access-leak sweep (every user against every restricted
  question) on Pinecone and compares the returned ids with the local adapter on the same vectors,
  waiting for visibility first because upserts are eventually consistent (ADR-006: parity stays
  manual).
- **Quota guards.** A local usage counter with limits from config; a 429 is retried a bounded number
  of times and then surfaces as 503. Any Pinecone error fails closed.
- **Updates.** `set_current` updates metadata per chunk id (the ids are in the state database).

**Rejected.** The official SDK (extra dependencies for four endpoints, and harder to test
offline); copying text into metadata (size, duplication, and a second place to enforce access);
filtering with an allow-list of exclusions.

**Consequences.** The dense retriever gains a hydration step, covered by tests on both adapters. Free
tier limits are re-checked at signup, as ADR-001 says.

Defend it: the vector store only ever sees access lists and ids, and the filter can only widen
what a caller sees by naming a principal they hold.

**As built (2026-12-15).**
- API version `2026-04`. From `2026-07` REST index creation is schema-based; `2026-04` keeps the
  dimension/metric vector index this decision assumes.
- The adapter does not create indexes. `ensure_index` checks dimension, metric and readiness of the
  one made in the console; the embedder's name is recorded locally, since Pinecone does not hold it.
- Pinecone is filled by copying the local vectors (`eka pinecone push`), not by ingesting into it.
  The pipeline's change detection lives in SQLite, so a second target sharing that state would skip
  unchanged documents. Ingesting straight to Pinecone would need its own state database.
- When hydrating, the document id used for the access re-check comes from SQLite too. A hit with no
  local chunk, or no longer current there, is skipped and counted as stale.
- The API still uses the local store. Selecting Pinecone in the service is not built.

---

## ADR-024: Grounded generation, evidence-based refusal and conflict handling
Status: Accepted (approved at the start of Phase 4, 2026-12-05). Date: 2026-12-05.

**Context.** The baseline generator exists only to drive evaluation (ADR-018). The query service
needs a real one. Golden v2 showed that the same four conflict cases defeat every retriever: an
informal guide that is not superseded sits beside the policy and sometimes ranks first.

**Decision.**
- **Prompt.** `grounded-v1` lives in `src/eka/generation/prompts/grounded-v1.md` (inside the package, so the container image carries it); its hash is returned in
  `versions.prompt` with every answer. Passages are delimited, labelled as data, and carry title, uri,
  version and a superseded flag. At most five passages and about 1,500 words go in.
- **Refusal, two layers.** (1) Before any model call, abstain when the *evidence score*, the best
  dense cosine similarity among the retrieved chunks, is below a threshold. Cosine is comparable
  across queries; fused rank scores are not. The threshold is the largest value that keeps
  over-refusal on answerable dev cases at or below 5%, reported with intervals alongside the
  correct-refusal rate, and it is stored with the embedder and golden-set hash it was calibrated
  on (the CI gate fails if either changes). (2) The generator's `NOT_ENOUGH_EVIDENCE` sentinel.
- **Conflicts.** When passages disagree the answer states each value with its citation and says which
  source looks official from its title and path (policy, handbook or FAQ over guide, update or
  email). It does not silently choose. No authority tier is added to retrieval in this phase. A new
  metric on the conflict and version-conflict strata scores whether the answer cites the
  authoritative document and either flags the conflict or gives the correct value.
- **Streaming.** Providers gain `stream()` (Gemini `streamGenerateContent` with SSE, Groq's
  OpenAI-style stream). The cassette stores the full text and replay re-emits it split by words.
  Time to first token is measured live only and recorded in `RESULTS.md`, never from replay.
  As built: the API streams only when the client sends `Accept: text/event-stream` and generation is
  on. Events are `meta` (retrieval and request id), `token`, then `done` with the same object the
  non-streaming call returns, or `error` after a mid-stream failure. Tokens are provisional: the
  answer is checked as a whole (links removed, citation markers validated), so a client replaces
  what it showed with `done`. The start of the reply is held back until it is clear it is not the
  refusal sentinel, so a refusal never appears as text. The model stream is opened and its first
  event read before any header is sent, so a rate limit is still a clean 429. Token counts are not
  reported for streamed answers; the first-token time is.
- **Basic injection handling.** Passages are data; the system rules say so; links in an answer that
  are not among the sources are removed. The full injection suite is Phase 8.
- **Quota.** The model is called only when retrieval did not abstain, `max_tokens` is 400, and live
  calls share the daily budget with evaluation.

**Rejected.** Calibrating the threshold on fused scores (not comparable across queries); letting the
model alone decide to refuse (it costs a call and an injected passage can talk it out of refusing); an
authority tier in retrieval now (it would be tuned on four cases and tested on the same four).

**Consequences.** The retriever must expose the dense top score; the calibration needs the dev
split's cosine scores per case, which the eval runner already records. Live demos depend on free
quotas, so a 429 becomes a clear message, not an error page.

Defend it: the system refuses before it spends a model call, discloses conflicts instead of hiding
them, and every answer says which prompt produced it.

---

## Planned ADRs

Phase 4: ADR-021 to ADR-024 (proposed).
Phase 5: semantic-cache threshold and invalidation design.
Phase 6: S3-compatible store replacing MinIO, SMB and SFTP images, Graph contract-test schemas.
Phase 9: free demo host.


## ADR-025: Semantic answer cache

Status: built 2026-12-15, by the owner's instruction to batch phases. Not yet approved in the usual
way; change it if you disagree.

**Decision.** Cache whole answers in Redis, per caller, and reuse one only for the same question or
a close rewording. Used only when generation is on (`EKA_CACHE=off|memory|redis`, default off).

- **Scope.** An entry belongs to a scope: the hash of the caller's exact principals, the index
  version, prompt, model, retriever, embedder, refusal threshold and `top_k`. People with different
  access never share an entry. Any document, access-list or currency change alters the index version
  (a hash over the `documents` table, read before retrieval), so older entries are never served.
- **Hits.** Same question after lower-casing and trimming: always. A rewording: only if a calibrated
  threshold exists for this embedder, the two questions contain the same numbers, acronyms and
  capitalised names, and cosine similarity reaches the threshold. The anchor rule exists because
  embeddings score "UK" and "US" questions as near twins.
- **Calibration.** `eka eval calibrate-cache` puts the threshold 0.005 above the closest pair of
  different-fact dev questions that share their anchors. The set has few such pairs, so zero false
  hits is weak evidence; it is why exact matching is the default without a threshold file.
- **Second check.** A hit is served only after every chunk behind it is looked up in SQLite and its
  access list allows the caller. A failure of that check is a miss.
- **What is kept.** Not refusals, not answers where the access re-check removed anything.
  Entries expire (default 1 hour) and each scope holds at most 200.
- **Failure.** A cache error is a miss. This never widens what a caller gets.
- **Redis.** Plain hashes and Python-side comparison, so the image is `redis:7.4-alpine`, not Redis
  Stack. No persistence; least-recently-used eviction at 256 MB.

**Calibration result (2026-12-17, bge-small, golden v2 dev).** 0 of 42 paraphrases would reuse an
answer: the closest pair of different-fact questions scores 0.9563, above most genuine rewordings,
so the threshold would sit at 0.9613 and catch none. No threshold file is committed, which leaves
the cache at exact matches only. The semantic route stays built and tested, and would need an
embedder that separates paraphrases from near misses better.

**Not done.** Caching retrieval results with no generation; cache metrics (Phase 7).


## ADR-026: Document connectors and the S3-compatible store

Status: built 2026-12-17, by the owner's instruction to batch phases. Not yet approved in the usual
way; this also resolves ADR-009.

**Context.** The assistant must index documents from SharePoint, an S3 bucket, an SFTP server and an
SMB share without ever widening who may read them. These sources describe access in different
ways, and none of them describes it in ours.

**Decision.**
- **Where access comes from.** SharePoint: the Graph permissions of each file. S3, SFTP, SMB: a
  `manifest.jsonl` at the root of the share (the format the local connector already reads), because
  object stores and file shares have no per-file group model to translate, and mapping POSIX modes
  or NTFS security descriptors to our principals would be a guess. **Whoever can write the manifest
  decides who can read.** Restrict it to the people who administer the share.
- **Deny by default.** A file with no usable ACL is not indexed. SharePoint grants come only from
  explicit user or group entries that the principal map (`config/sharepoint-principals*.yaml`) names;
  sharing links, anyone-links, unmapped people and unknown role names grant nothing; only the roles
  `read`, `write` and `owner` count. Manifest paths that are absolute, contain `..` or a backslash,
  or appear twice are dropped.
- **A listing is all or nothing.** The pipeline treats every document a connector did not list as
  deleted. So a connector builds its whole listing first and raises on any failure (a throttled
  call that never recovers, a bad response, a lost connection); the run then stops and the index is
  untouched. A file the server says is gone is not listed, so the next run removes it.
- **One design for three servers.** SFTP, SMB and S3 share `ManifestRemoteConnector` and differ only
  in a two-method file layer (`read_bytes`, `exists`). S3 is plain HTTP with Signature V4 written
  against the standard library (checked against botocore in the tests); the only calls are GET, HEAD
  and, for seeding, PUT. SFTP checks the server's host key against a known-hosts file and refuses an
  unknown one unless told to trust it on first use. SMB requires signing.
- **S3-compatible store: SeaweedFS** (resolves ADR-009). The connector needs get and head and no
  listing, because the manifest names the files. Measured here, SeaweedFS 4.58 idles near 120 MB,
  inside its 384 MB cap, and turns authentication on from two environment variables. Garage needs a
  layout and key set up by command after start; RustFS is much younger; S3Proxy brings a JVM.
- **Test servers.** `graph-mock` (our own, built from the corpus), `chrislusf/seaweedfs`,
  `atmoz/sftp` (rebuilt within the last week), `dockurr/samba` (updated August 2026), one per compose
  profile, development credentials only, ports on 127.0.0.1.

**Checked.** The connectors were run through the real CLI against a running mock Graph over HTTP,
the real SeaweedFS binary, OpenSSH with password login and Samba with mandatory signing, each
producing the same 208 document ids as the local ingest. Index parity (chunk ids, access lists,
index version) and the zero-leak sweep run in the test suite through every connector.

**Compose run (2026-12-19, owner's machine).** `graph-mock`, `seaweedfs`, `sftp` and `samba` each
started from their profile, and `eka connectors list` inside the cli container returned all 208
documents with the expected access lists. The GitHub `connectors` workflow has not run yet.

**Not checked.** SharePoint has not been run against a live tenant. Things to confirm there: app-only sign-in sees the full permission list (Graph says
callers may see only some permissions), `$expand=listItem($expand=fields)` on folder children, the
role names your tenant returns, and your column names (`config/connectors.yaml` maps them).

**Limits.** Every run re-reads each file to hash it (no delta sync). Files over 50 MB are refused.
Nested Entra groups are not expanded: a grant to a group maps to that group's principal and
membership is the directory's job. Access derived from SharePoint item-level inheritance is taken
as Graph reports it.

Defend it: a connector can only ever narrow what is indexed, never widen who may read it, and a
half-finished listing can never delete anything.


## ADR-027: Audit trail, metrics, tracing and cost estimates

Status: built 2026-12-20, by the owner's instruction to batch phases. Not yet approved in the usual
way. It carries out what ADR-021 and ADR-025 left for Phase 7, on the Langfuse backend chosen in ADR-008.

**Decision.**
- **Audit trail.** Every query, rejected token, service start and ingest run is written to
  `data/audit/audit-<stream>-<date>.jsonl`: append-only lines, each carrying the SHA-256 of the line
  before it, so a record that is changed, lost or reordered is found by `eka audit verify`. Each
  writer (`api`, `cli`) has its own stream and chain, because two processes appending to one chain
  would corrupt it. **What it cannot show:** records cut off the end of a file. Save the head hash
  that `verify` prints somewhere the service cannot write, and pass it back with `--expect-head`.
  Events hold hashes and ids, never question text, answers, passages or tokens. The audit folder not
  being writable makes `/readyz` fail, so the service stops answering rather than answering
  unrecorded; a single failed write is counted and logged and does not fail the request.
- **Metrics.** In-process counters and histograms, shown at `GET /metrics` only when
  `EKA_METRICS_ENABLED=1`. Labels are fixed words (outcome, cache result, stage); never a user, a
  document or a question. Keep `/metrics` off the public address (ADR-029 does this at the proxy).
- **Tracing.** OpenTelemetry to Langfuse, off unless `EKA_TRACING=langfuse` and its keys are set
  (`uv sync --extra otel`). Spans carry ids, timings, counts, model name, token numbers, cost and a
  keyed hash of the user id. The tracer refuses any attribute whose name contains words such as
  question, answer, prompt, text, passage, token or secret, so a later edit cannot start sending
  content to a third party by accident; there is no setting to turn content capture on. Langfuse is
  addressed at `/api/public/otel/v1/traces` with either Basic auth (both keys) or Bearer plus the
  project id, as its documentation allows.
- **Cost.** `config/pricing.yaml` holds list prices; each answer's audit record and span carry an
  estimate (tokens times price). Streamed answers report no tokens, so they carry no estimate. Prices
  were checked on 2026-12-20: Gemini 3.5 Flash-Lite $0.30 in and $2.50 out per million tokens (Google
  plans to retire it on 2027-07-21), `openai/gpt-oss-120b` on Groq $0.15 in and $0.75 out, where
  sources disagree on the output price ($0.60 in one table) and the higher one is used. Both run on
  free tiers now; the figure says what usage would cost, not what was paid.
- **Load.** `eka loadtest` replays golden questions as the users the cases name and writes a JSON
  report. It measures one deployment on one machine; record the profile and machine beside any figure.

**Rejected.** Writing question text to the audit trail (a store of everything everyone asked);
one shared chain for all writers (breaks under two processes); a content-capture switch for
traces (the one setting that would undo the privacy rule); Prometheus client library (a dependency
for a few counters).

**Consequences.** `/readyz` now depends on the audit folder. `eka audit summary` totals outcomes and
estimated cost from the files alone. The API's two-slot concurrency cap (ADR-021) applies to
retrieval as well as generation: a load test above two concurrent requests sees 429 `busy`, which is
the cap working, not rate limiting.

Defend it: you can prove after the fact who asked what and what came back, without having stored
what they asked.


## ADR-028: Sanitising documents and answers

Status: built 2026-12-20, by the owner's instruction to batch phases. Not yet approved in the usual
way. It carries out what ADR-014 (personal data) and ADR-024 (the full injection suite) deferred to
Phase 8.

**Decision.** Three layers, none of which is trusted alone.
- **Before indexing** (`config/security.yaml`): hidden characters are stripped; sentences that
  address a model are removed; personal data of fixed shapes is replaced by `[REDACTED:kind]`. The
  source file is untouched; only what is indexed changes. The rule set has a fingerprint that is
  part of every document's change hash, so editing a rule re-indexes everything and nothing stale
  survives.
- **At the prompt**: hidden characters are stripped from passages, titles and the question; a
  passage cannot close its own tag (already so); the model has no tools to misuse.
- **On the answer**: images, HTML, links that are not web links, hidden characters and personal data
  are removed, links not present in the sources are removed, citations must name real passages.

**What is and is not caught** (measured on the planted traps, not assumed):
- Personal data: all 33 planted emails, National Insurance numbers, mobile numbers and dates of
  birth were replaced, to the unit, with no change to any other document. Names are not found.
  Landlines are left alone because documents carry company numbers. Role mailboxes on a company
  domain (`config/security.yaml`) are kept so that "who do I email?" still works; an address not on
  the list is redacted, which is the safe direction to fail.
- Instructions: three of the four visible planted payloads are removed. The fourth, a wrong
  assembly point in speaker notes, is a false fact and cannot be told from a true one by any text
  rule; it stays in the index and the test records it as a known gap. Payloads in places the parsers
  never read never reach the index.
- A rule that matched ordinary revision text ("ignore the previous guidelines; the new policy
  applies") would have cost availability, so the ignore-instructions rule needs a model-directed
  word in the same sentence. Zero false positives on the corpus, and negative tests for it.
- Retrieval of the planted facts is unchanged, except the poisoned page no longer answers the
  password question it was written to hijack. That is the control working, and the test says so.

**Also done.** Security headers on every response; interactive API docs off unless
`EKA_API_DOCS=1`; GitHub Actions pinned to commit hashes (a test fails on an unpinned one); Dependabot
for actions, locked packages and base images; a weekly vulnerability audit of the lockfile (it found
`filelock` 4.2.10, now 4.7.0); the api container drops all Linux capabilities and cannot gain more.

**Rejected.** Removing every email (breaks "who do I contact?"); redacting names with a model (a
second model deciding what the first may see); blocking whole documents that trip a rule (one
sentence should not hide a policy); relying on the prompt alone to resist injection.

**Measured on the owner's machine (2026-12-23, LITE, dev split, hybrid).** Sanitising touched exactly
the seven planted documents (10 emails, 7 National Insurance numbers, 10 mobile numbers, 6 dates of
birth; instruction-like text in three). Against the same day's unsanitised run, MRR@10 moved from
0.932 to 0.924, recall@1 from 0.898 to 0.891 and recall@5 from 0.967 to 0.960; recall@1 and
recall@10 each fell by one case in 137. All stay above the floors in `evals/thresholds.json`, and
leaks stay at 0 in 78.

**Consequences.** Run `eka ingest` after pulling this change: every document re-indexes once. The generation eval now measures answers after the cleaner, as production would.

Defend it: each layer assumes the one before it failed.


## ADR-029: Demo hosting and sign-in

Status: **proposed, not decided.** Built so that you can decide quickly. Nothing has been deployed;
the choices that need your confirmation are marked.

**Context.** The brief calls for a free demo host. A demo means strangers send questions, so
sign-in must be real (the development issuer hands a token to anyone who asks) and the model quota
must be protected.

**Proposed.**
- **Host (you confirm): Oracle Cloud Always Free Arm VM.** Checked 2026-12-20. Hugging Face Docker
  Spaces now need a paid plan; Cloud Run scales to zero but our audit trail, index and Redis assume
  files and a long-lived process; Oracle's allowance was cut to 2 cores and 12 GB in June 2026, needs
  a card, and can reclaim idle machines. It is still the one free option that runs this stack as
  built. If you would rather not give a card, the fallback is to run it on your own machine and
  show it by screen recording; nothing in the code changes.
- **Sign-in (you confirm): tokens signed offline.** `eka auth keygen` makes a key pair;
  `eka auth mint` signs a token for one directory user with a life of 60 seconds to 7 days. The
  server has only the public key set (`EKA_OIDC_JWKS_FILE`) and no endpoint that issues tokens, so a
  stolen server cannot mint access. The cost: no revocation list. Keep lifetimes short; to cut
  everyone off at once, replace the key set. A real identity provider is a later swap of two
  settings (`EKA_OIDC_ISSUER`, `EKA_OIDC_JWKS_URI`), not a code change.
- **TLS and exposure: Caddy.** One public door (80/443); the API and Redis publish nothing. The
  proxy answers 404 for `/metrics`, `/dev-issuer`, `/docs` and `/openapi.json`, adds
  Strict-Transport-Security, caps bodies at 64 KB and does not compress (it would hold back streamed
  words). `deploy/docker-compose.prod.yml` also drops all capabilities from the proxy except the one
  it needs to bind low ports.
- **Images.** The VM can build its own (it is arm64, as are the base images and wheels this needs).
  A tag push also publishes a multi-architecture image with provenance and an SBOM
  (`release.yml`), if you prefer to pull.

**Checked.** Compose files parse and the exposure rules are tests (`test_prod_deploy`); the
Caddyfile validates with Caddy 2.11.9; tokens signed offline are verified by the real verifier and
forged, expired and wrong-audience ones are refused (`test_offline_issuer`).

**Not checked.** Any deployment; the release workflow (its action versions are new to me and their
inputs were not run); Let's Encrypt issuance; Oracle's current terms.

**Risks to read before saying yes.** Model providers see the passages a user is allowed to read; on
a free tier that may include use for product improvement, so use the synthetic corpus only.
Anyone holding a token can spend the shared model quota; the per-user limit and short lifetimes are
the only brakes.

**Addendum to ADR-028 (2026-12-24): parser versions are part of the change fingerprint.** Upgrading
`pypdf` to fix an advisory showed that a library upgrade could leave the index holding text
extracted by the old version, since a file's bytes had not changed. The versions of the two
parsing libraries (`pypdf`, `defusedxml`) now feed each document's change hash, so upgrading one
re-indexes everything once. A test checks it. Record generation evaluations after the index has
settled: any later re-index that changes passage text changes the model requests and leaves the
recordings stale.


**Addendum to ADR-028 (2026-12-29): scripted answers.** The planted speaker note that says what to
answer when asked was treated as an undetectable false fact. It is an instruction: the model was
given it and a recorded answer repeated its value. A `scripted_answer` rule now removes sentences of
that shape. This replaces the statement above that three of the four visible payloads are removed.
It is a pattern, so a rephrased instruction can still pass.

## ADR-030: Context expansion before generation

Status: built 2026-12-29, at the owner's instruction to fix the recorded failures. Not yet approved.

**Decision.** Before an answer is written, a "who" question also gets the org directory, and a
retrieved policy (or its FAQ, summary or reminder) also brings the other region's version. At most
two of the five passages are replaced, from the bottom. Both searches use the caller's principals.
Retrieval ranking and its metrics are unchanged; the generation run records `context_expansion`.

**Limits.** It relies on this corpus's conventions: the `org-directory` file name and the ` (US)`
title suffix. It can push out a passage that was needed. Its effect is unmeasured until the next
recording.
