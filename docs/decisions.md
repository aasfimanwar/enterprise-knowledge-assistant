# Decisions at a glance

One line for each record in [DECISIONS.md](../DECISIONS.md), which has the context, the options
rejected and the consequences. ADRs 025 to 029 were written and built in one batch at the owner's
instruction, without the usual approval step between them; their status lines say so.

| ADR | Decision | Status |
|---|---|---|
| ADR-001 | Vector store is Pinecone Starter behind a `VectorStore` interface | Accepted |
| ADR-002 | Local embeddings, pinned and enforced | Accepted |
| ADR-003 | SQLite for BM25 keyword search and operational state | Accepted (approved 2026-11-16) |
| ADR-004 | LITE and FULL profiles and a hard memory budget | Accepted |
| ADR-005 | LLM providers, judge separation and record/replay | Accepted |
| ADR-006 | Evaluation protocol and CI gating | Accepted |
| ADR-007 | Tooling and repository conventions | Accepted (approved 2026-11-16) |
| ADR-008 | Observability backend | Accepted |
| ADR-009 | S3-compatible dev store replaces MinIO | Accepted (approved 2026-11-16; replacement product chosen in Phase 6) |
| ADR-010 | Local embeddings run on ONNX Runtime through fastembed | Accepted (approved at the Phase 1 gate, 2026-11-29) |
| ADR-011 | The local vector adapter is Qdrant's embedded mode | Accepted (approved at the Phase 1 gate, 2026-11-29) |
| ADR-012 | Chunking, version handling and duplicate handling | Accepted (approved at the Phase 1 gate, 2026-11-29) |
| ADR-013 | Parsers: standard library, `pypdf` and `defusedxml` | Accepted (approved at the Phase 1 gate, 2026-11-29) |
| ADR-014 | The corpus is generated, committed, and fenced from retrieval logic | Accepted (approved at the Phase 1 gate, 2026-11-29) |
| ADR-015 | A CLI container for machines that block native packages | Accepted (approved at the Phase 1 gate, 2026-11-29) |
| ADR-016 | Verification runs in a container when the host blocks native executables | Accepted (approved at the Phase 1 gate, 2026-11-29) |
| ADR-017 | Golden set, metric definitions and the locked test split | Proposed (approve at the Phase 2 gate) |
| ADR-018 | Baseline generator, judge and the human grading pass | Needs decision (adds scope beyond the Phase 2 line in the brief; see below) |
| ADR-019 | Hybrid retrieval, fusion, duplicate collapse and the reranker | Accepted (approved at the Phase 3 gate, 2026-12-05) |
| ADR-020 | Golden v2, a paraphrase stratum, and failure listing | Accepted (approved at the Phase 3 gate, 2026-12-05) |
| ADR-021 | Query service shape, limits and failure behaviour | Accepted (approved at the start of Phase 4, 2026-12-05) |
| ADR-022 | Authentication is issuer-agnostic OIDC/JWT with a built-in dev issuer | Accepted (approved at the start of Phase 4, 2026-12-05) |
| ADR-023 | Pinecone adapter, ACL filter schema and quota guards | Accepted (approved at the start of Phase 4, 2026-12-05) |
| ADR-024 | Grounded generation, evidence-based refusal and conflict handling | Accepted (approved at the start of Phase 4, 2026-12-05) |
| ADR-025 | Semantic answer cache | Built, not yet approved |
| ADR-026 | Document connectors and the S3-compatible store | Built, not yet approved |
| ADR-027 | Audit trail, metrics, tracing and cost estimates | Built, not yet approved |
| ADR-028 | Sanitising documents and answers | Built, not yet approved |
| ADR-029 | Demo hosting and sign-in | Proposed, awaiting your decision |
| ADR-030 | Context expansion before generation | Built, not yet approved |
