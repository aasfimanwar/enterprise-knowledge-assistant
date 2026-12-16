# Phase 4 plan: query service, OIDC auth, ACL at query time, Pinecone adapter

Status: ADR-021 to 024 approved 2026-12-05; steps 4a, 4b and 4c done; 4d is built and tested offline (its manual parity run is still to do); 4e (compose and CI) is built; its first CI run is pending. Decisions are ADR-021 (API shape), ADR-022 (auth), ADR-023 (Pinecone
adapter and filter schema) and ADR-024 (grounded generation, refusal, conflicts). Build order and acceptance tests
below are the contract for each step.

## What Phase 4 delivers

An authenticated HTTP service that takes a question and a token, retrieves with the caller's access
rights, answers with citations or refuses, and streams the result. Plus a Pinecone store behind the
same interface the local store already uses.

## Build order (each step ends with tests and a patch you can run)

| Step | Delivers | Done when |
|------|----------|-----------|
| 4a | Token verifier and dev issuer (ADR-022) | **Done.** 66 auth tests pass, including every hostile-token case below; `whoami` arrives with 4b |
| 4b | API skeleton with `healthz`, `readyz`, `whoami`, and `query` returning retrieval only (ADR-021) | **Done.** 52 API and security tests pass, including a leak sweep of every user against the restricted questions through the HTTP endpoint |
| 4c | Grounded generator, evidence-based refusal, conflict handling, streaming (ADR-024) | **Done.** Generator, refusal threshold calibration, conflict metrics, API answer path and streaming. Live numbers need your LITE run and recorded model calls |
| 4d | Pinecone adapter and hydration from SQLite (ADR-023) | **Built.** Fake-transport tests pass; checklist in `docs/pinecone-parity.md`; live run pending |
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

## Notes from building 4a and 4b

- A hostile-token test found that an ES256 token presented against an RSA key raised a bare
  `TypeError`, which the API would have turned into a 500. The verifier now checks that the key type
  matches the algorithm before any signature code runs.
- `POST /v1/query` returns JSON only so far. Server-sent events arrive with generation in 4c.
- The state database is now opened with `check_same_thread=False` because the API serves from worker
  threads; the API serialises every retrieval with one lock, as ADR-021's single-worker decision
  assumes.
- The API container will need the `ml` extra (embedder and local vector store). That is a 4e change
  to the compose build arguments, not a source change.
- A request with a body that is not valid JSON is answered 422 before the token is checked. Nothing
  sensitive is revealed, but it is a known ordering quirk of the framework.
- Qdrant's local store takes a file lock, so the API and an ingest run cannot use the same data
  folder at the same time. 4e documents the order: ingest, then start the API.

## Notes from building 4c, part 1

- **Retrieval was not reproducible, and replay found it.** The recorded-generation test failed only
  after other tests had run. The cause: copies of one chunk score the same up to float noise of
  about 1e-8 that changes between calls, so near-tied chunks came back in a different order, and a
  different subset at the cut. The retrieval order feeds the model request, so a recording could
  miss. Dense retrieval now ranks on scores rounded to 5 places, breaks ties by chunk id, and
  widens its fetch until the cut is clear of any tie group. Three tests cover it (a shuffling store,
  a large tie group, float noise). Numbers in `RESULTS.md` made before this change may move
  slightly on re-run; the CI floors are lower bounds and should still hold.
- **One value can live in two documents with different access lists.** The contact mobile number is
  in the HR contact sheet (HR only) and in the operations emergency list (operations and HR), so a
  member of operations seeing it through the second document is correct. The planted ground truth
  lists only the first document. The API leak test therefore checks each returned chunk's document
  against the access oracle instead of searching answer text for a needle. Redacting personal data
  in documents someone is allowed to read is Phase 8.
- **Evidence scores are now recorded on every retrieval case**, which is what the refusal
  threshold is calibrated from. Runs made before this change do not have them.
- **The service refuses to answer unless generation is fully ready:** a threshold calibrated for the
  loaded embedder, a model configuration and a client. Anything missing is a readiness problem and
  a 503, never an answer without a gate.

## Notes from building 4c, part 2 (streaming)

- Streaming goes through the same recordings as ordinary calls. A streamed call stores its full text
  under the same request key, replay re-emits any recording word by word, and an abandoned stream is
  never recorded.
- A mid-stream provider failure cannot change the HTTP status any more, so it ends the stream with an
  `error` event and an audit outcome of `error:stream`. Failures before the first token are ordinary
  429 or 503 responses.
- A client that disconnects mid-answer closes the stream, which gives its concurrency slot back and
  audits `client_closed`. The framework's test client buffers whole responses, so this one path is
  covered by reading the code and by the normal-completion and error-path slot tests, not by a test
  that actually hangs up. It will be exercised for real in 4e against the running container.
