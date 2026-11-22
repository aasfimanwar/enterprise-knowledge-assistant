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

**Open check.** Confirm FTS5 is compiled into the Python SQLite build on the Windows laptop in
Phase 1 (`PRAGMA compile_options`).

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

## Planned ADRs

Phase 1: local vector adapter, chunking defaults, embedding model download and caching.
Phase 4: auth issuer (Dex or built-in), Pinecone ACL filter schema.
Phase 5: semantic-cache threshold and invalidation design.
Phase 6: SMB and SFTP images, Graph contract-test schema source.
Phase 9: free demo host.
