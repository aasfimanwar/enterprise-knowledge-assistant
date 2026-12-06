# Phase 4 plan: query service, OIDC auth, ACL at query time, Pinecone adapter

Status: design for approval. Decisions are ADR-021 (API shape), ADR-022 (auth), ADR-023 (Pinecone
adapter and filter schema) and ADR-024 (grounded generation, refusal, conflicts). Nothing below is
built until those are approved.

## What Phase 4 delivers

An authenticated HTTP service that takes a question and a token, retrieves with the caller's access
rights, answers with citations or refuses, and streams the result. Plus a Pinecone store behind the
same interface the local store already uses.

## Build order (each step ends with tests and a patch you can run)

| Step | Delivers | Done when |
|------|----------|-----------|
| 4a | Token verifier and dev issuer (ADR-022) | Hostile-token tests pass (below); `whoami` reflects the token |
| 4b | API skeleton with `healthz`, `readyz`, `whoami`, and `query` returning retrieval only (ADR-021) | A leak sweep through the API finds no restricted document for any user |
| 4c | Grounded generator, evidence-based refusal, conflict handling, streaming (ADR-024) | Replayed generation run scores refusal and conflict metrics; threshold calibration report recorded |
| 4d | Pinecone adapter and hydration from SQLite (ADR-023) | Fake-transport tests pass; the manual parity checklist is documented and ready to run |
| 4e | `api` service in compose (`core` profile), CI smoke, docs | `/healthz` answers, an unauthenticated query is 401, memory under 1 GiB |

## Acceptance tests (written before the code they test)

**Verifier (4a).** Accepts a good token. Rejects: expired, not yet valid, wrong issuer, wrong
audience, bad signature, `alg: none`, an HS256 token signed with the public key, a missing `kid`, an
unknown `kid` (one re-fetch, then reject), `jku` or `x5u` headers, an oversized token, too many groups.
Principals are built only from the token. An unknown key re-fetch is rate limited.

**API (4b).** No token is 401; a malformed token is 401 and never echoed back. Every user asking every
restricted question gets no restricted uri in the retrieval summary, the citations or the answer text.
The rate limit, body limit and question-length limit hold. A store failure is 503 and the response
contains no partial results. The audit event contains the question's hash and not its text, and no
token.

**Generator (4c).** The refusal threshold, its interval and the correct-refusal and over-refusal
rates are reported on dev. A conflict-stratum metric is reported next to the existing ones. Prompt
hash appears in every answer. A replayed run with a changed prompt fails as a replay miss.

**Pinecone (4d).** The request body for every query contains the principals under `$in`, contains no
`$ne` or `$nin`, and a 429 is retried a bounded number of times and then fails closed. Chunk text
comes from SQLite, never from Pinecone.

## What I need from you

1. Approve ADR-021 to ADR-024, or change any of them. The ones that are hard to reverse once built
   are ADR-022 (auth) and ADR-023 (metadata schema).
2. Before step 4c can be measured live: the Gemini and Groq keys and the confirmed model ids from
   Phase 2. Without them everything is built and tested against recordings only.
3. Before the manual Pinecone parity run: a Pinecone Starter account and the limits shown at signup.
   Not needed to build.

## Risks I already see

- The refusal threshold is calibrated on 20 unanswerable and adversarial dev cases; its interval
  will be wide. The report will say so.
- The conflict policy discloses instead of choosing. If the model fails to disclose, the answer is
  the exact failure ADR-020 found, and the next option is an authority tier at ingestion.
- Free-tier quotas make a live demo fragile; the service must return a clear 429, not hang.
- `cryptography` is a native dependency; it is only exercised inside the containers.
