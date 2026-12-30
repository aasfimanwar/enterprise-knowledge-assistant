# Enterprise Knowledge Assistant

Ask a question in plain English and get an answer with citations, drawn only from the documents
you are allowed to read. The same question asked by two people can get two different answers, and
that is the point.

It is built to be measured, not just demonstrated: every number below comes from a recorded run,
and the places where it falls short are written down in [docs/security.md](docs/security.md) and
[DECISIONS.md](DECISIONS.md).

## What it does

- **Reads documents from five places**: local files, SharePoint (through Microsoft Graph), an
  S3-compatible bucket, SFTP and SMB. Each document arrives with its access list. No access list,
  no indexing.
- **Finds the right passages** with keyword and vector search combined, applying the caller's access
  *before* ranking and checking it again against a second source of truth afterwards.
- **Answers only from what it found**, cites passages, says "not enough evidence" when that is true,
  and says so when two documents disagree.
- **Protects what it reads**: removes personal data and instructions aimed at the model before
  indexing, and cleans the model's answer before anyone sees it.
- **Leaves a trail**: a tamper-evident audit log, metrics, optional traces and an estimate of what
  each answer would cost at list price.

## Results

LITE profile (a laptop with 8 GB), golden set `golden-8538c6a5ba80`, 95% bootstrap intervals. The
system was changed only in response to the dev split. The test split was locked and run once, on
2026-12-30, after the last change. Every run is logged in [RESULTS.md](RESULTS.md).

| Measure | Locked test (65 cases) | Dev (157 cases) |
|---|---|---|
| Retrieval MRR@10 | 0.942 | 0.928 |
| Retrieval recall@5 | 0.991 | 0.960 |
| Access leaks | 0 (40 sweep queries) | 0 (78 sweep queries) |
| Correct refusals | 9 of 9 | 20 of 20 |
| Refused although answerable | 0.089 (5 of 56) | 0.080 |
| Expected value present in the answer | 0.844 | 0.912 |
| Answer correct (model judge) | 0.892 [0.815, 0.969] | 0.854 [0.796, 0.904] |
| Faithful to passages (model judge) | 0.961 | 0.960 |

- **The judge scores are not validated against a human.** They come from a second model
  (gpt-oss-120b) and should be read as indicative. It has at least one known error: it rejected a
  correct answer over a misspelling that was not there.
- The test split is small, so its intervals are wide. A higher test score than dev does not mean
  the system does better on unseen questions.
- Known weaknesses: reworded questions are sometimes refused; where a US policy differs, the answer
  may give both figures when only one was wanted; and conflicting documents are the hardest group
  (0.750 on 16 test cases).

Which search to use (dev split, measured before the Phase 8 sanitiser):

| Retriever | MRR@10 | recall@1 | recall@5 | median time |
|---|---|---|---|---|
| dense (bge-small) | 0.857 | 0.763 | 0.949 | 34 ms |
| keyword (BM25) | 0.897 | 0.850 | 0.942 | 4 ms |
| **hybrid (rank fusion)** | **0.935** | **0.901** | **0.967** | 68 ms |
| hybrid + cross-encoder rerank | 0.927 | 0.876 | 0.971 | 1277 ms |

Combining the two searches beat either alone. The reranker made first-place accuracy slightly worse
at about nineteen times the latency, so it is off by default.

## How it works

```mermaid
flowchart LR
  S[SharePoint / S3 / SFTP / SMB / files] --> C[connectors<br/>access list or nothing]
  C --> Z[sanitise<br/>personal data, injected text]
  Z --> I[parse, chunk, embed]
  I --> V[(vector store)]
  I --> Q[(SQLite: text, access lists, keyword index)]
  U[signed-in user] --> A[API<br/>token, limits]
  A --> K{answer cache<br/>scoped to this user's access}
  K -- miss --> R[hybrid search<br/>access applied, then re-checked]
  R --> G[grounded answer<br/>refuse if thin, cite, clean]
  V --> R
  Q --> R
  G --> A
  A -.-> L[audit log, metrics, traces]
```

The components, the query path and the places access is enforced are in
[docs/architecture.md](docs/architecture.md).

## Try it

Python 3.12 with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --all-extras
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
uv run eka doctor                         # can this machine run it?
uv run eka corpus verify                  # the synthetic corpus matches its manifest
uv run eka ingest --profile lite          # add --profile hashing to stay offline
uv run eka query "How many days of annual leave do UK employees get?" --as bob
uv run eka query "Show me the Director salary band" --as gina    # a contractor: nothing leaks
```

If your machine blocks native Python packages (Windows Application Control), everything runs in a
container instead: `docker compose --profile verify run --rm --build verify` runs the checks and
`docker compose --profile tools run --rm cli <command>` runs any command above. See
[docs/windows-setup.md](docs/windows-setup.md).

The service, with sign-in switched to the built-in development issuer:

```bash
docker compose --profile tools run --rm cli ingest --profile lite
EKA_DEV_ISSUER=1 docker compose --profile core up -d --build --wait
curl http://127.0.0.1:8000/readyz
```

Index from another source, check the audit trail, measure the service:

```bash
uv run eka connectors list --from sharepoint        # see docs/connectors.md for the test servers
uv run eka audit verify                             # was any record changed, lost or reordered?
uv run eka audit summary                            # outcomes and estimated cost
uv run eka loadtest --url http://127.0.0.1:8000     # needs the service running
```

## Phases

| Phase | Scope | State |
|---:|---|---|
| 0 | Architecture, decisions, skeleton, CI | Done |
| 1 | Synthetic corpus, ingestion, baseline retrieval | Done |
| 2 | Evaluation harness, golden set, judge | Done. The judge is **not** validated against a human |
| 3 | Hybrid retrieval, fusion, reranker, ablations | Done |
| 4 | API, sign-in, access at query time, grounded answers, Pinecone | Done. The Pinecone parity run is manual and not yet run ([docs/pinecone-parity.md](docs/pinecone-parity.md)) |
| 5 | Answer cache | Done. No safe similarity threshold exists with this embedder, so it reuses answers only for the same question (ADR-025) |
| 6 | Connectors: SharePoint, S3, SFTP, SMB | Done and run against real servers. SharePoint not yet run against a live tenant ([docs/connectors.md](docs/connectors.md)) |
| 7 | Audit trail, metrics, tracing, cost estimates, load test | Done |
| 8 | Personal-data removal, injection defences, supply-chain checks | Done ([docs/security.md](docs/security.md)) |
| 9 | Demo deployment | Built, **not deployed**; host and sign-in await your decision (ADR-029, [docs/deploy.md](docs/deploy.md)) |
| 10 | Documentation | This, plus the files below |

## What it does not do

The honest list is in [docs/security.md](docs/security.md#not-covered-on-purpose-or-for-now). The
short version: a false fact in a document looks like any other fact; names are not redacted; the
model provider sees the passages a user may read; there is one server and one process; and the
demo has never been deployed.

## Documents

- [docs/architecture.md](docs/architecture.md): components, query path, where access is enforced
- [docs/decisions.md](docs/decisions.md): every decision in one table; [DECISIONS.md](DECISIONS.md) has the reasoning and the alternatives rejected
- [docs/security.md](docs/security.md): threats, controls, the tests that prove them, and the gaps
- [docs/connectors.md](docs/connectors.md), [docs/deploy.md](docs/deploy.md), [docs/corpus.md](docs/corpus.md), [docs/pinecone-parity.md](docs/pinecone-parity.md)
- [docs/interview-notes.md](docs/interview-notes.md): the decisions I would defend, and what went wrong
- [RESULTS.md](RESULTS.md): every evaluation run with its configuration
- [LEARNINGS.md](LEARNINGS.md): what broke and how it was fixed
- [evals/README.md](evals/README.md): the golden set, recordings and thresholds
- [SECURITY.md](SECURITY.md): how to report a problem

## Repository map

| Folder | Holds |
|---|---|
| `src/eka/connectors` | SharePoint (Graph), S3, SFTP, SMB, local files, and the test stand-in for Graph |
| `src/eka/ingestion`, `retrieval`, `vectorstore` | parsing, chunking, search, the local and Pinecone stores |
| `src/eka/generation`, `cache`, `security` | grounded answers, the answer cache, sanitising |
| `src/eka/api`, `auth`, `observability` | the service, sign-in, audit, metrics, tracing |
| `src/eka/evals` | the evaluation harness |
| `corpus/` | the synthetic company, with ground truth for every planted trap |
| `deploy/` | production compose file and proxy configuration |
