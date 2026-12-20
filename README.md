# Enterprise Knowledge Assistant

A multi-source, ACL-aware enterprise RAG system built to be measured: it answers questions over
local files, SharePoint (via Microsoft Graph) and server sources, cites its sources, respects who
may see what, and reports evaluation, latency and cost numbers from real runs only.

> Status: **Phase 1 (corpus and core pipeline)**. Local files are ingested, chunked, embedded and
> searched from a CLI, with access control. There is no answer generation and no API beyond
> `/healthz` yet. See the phase table below.

## Quick start

```bash
docker compose --profile core up --build --wait
curl http://127.0.0.1:8000/healthz
docker compose --profile core down
```

Local development (Python 3.12, [uv](https://docs.astral.sh/uv/)):

```bash
uv sync --all-extras
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
uv run pre-commit install --hook-type pre-commit --hook-type commit-msg
```

Try the pipeline on the synthetic corpus (the first real run downloads the embedding model):

```bash
uv run eka doctor                                   # can this machine run it?
uv run eka corpus verify                            # corpus matches its manifest
uv run eka ingest --profile lite                    # bge-small; add --profile hashing to stay offline
uv run eka query "How many days of annual leave do UK employees get?" --as bob
uv run eka query "Show me the Director salary band" --as gina    # a contractor: nothing leaks
uv run eka status
```

If Windows blocks native packages, the same commands run in a container:
`docker compose --profile tools run --rm cli doctor`.

Windows laptop setup and the 8 GB memory rules: [docs/windows-setup.md](docs/windows-setup.md).

## Documents

- [docs/architecture.md](docs/architecture.md): components, query path, ACL enforcement points, eval flow
- [docs/corpus.md](docs/corpus.md): the synthetic corpus, its traps, ground truth and limitations
- [DECISIONS.md](DECISIONS.md): ADRs with rejected alternatives
- [RESULTS.md](RESULTS.md): every evaluation run with its configuration
- [evals/README.md](evals/README.md): golden set, cassettes, thresholds, the test-split log
- [LEARNINGS.md](LEARNINGS.md): what broke and how it was fixed

## Phases

| Phase | Scope | Status |
|------:|-------|--------|
| 0 | Architecture, ADRs, skeleton, compose, CI | Done |
| 1 | Synthetic corpus and core pipeline on local files | Done |
| 2 | Evaluation harness, golden set, baseline, judge calibration | Code done; generation recording and judge calibration still need you |
| 3 | Hybrid retrieval, RRF, reranker, ablations | Done |
| 4 | API, OIDC auth, ACL at query time, Pinecone adapter | In progress (4a to 4c done: auth, query API, grounded generation and streaming; Pinecone adapter next) |
| 5 | Semantic cache and cache evaluation | Not started |
| 6 | Connectors: SharePoint (mock Graph), SFTP/SMB, S3 | Not started |
| 7 | Observability, cost, audit log, dashboard, runbook | Not started |
| 8 | Security: injection, PII, OWASP LLM checklist | Not started |
| 9 | Delivery: Docker, Bicep, free-host demo | Not started |
| 10 | Documentation and demo script | Not started |

## Licence

MIT. Uses only public and synthetic data.

## Index from a connector

SharePoint (through Microsoft Graph), S3, SFTP and SMB each have a test server in compose. See
`docs/connectors.md` for the steps, and ADR-026 for what each source can and cannot promise.

## Run the API

    docker compose --profile tools run --rm cli ingest --profile lite --corpus corpus/synthetic
    $env:EKA_DEV_ISSUER = "1"      # local development only; no real sign-in
    docker compose --profile core up -d --build --wait
    curl http://127.0.0.1:8000/readyz

Stop the API before running `ingest` again. The `cli` and `core` profiles share `./data` and should
not run together.
