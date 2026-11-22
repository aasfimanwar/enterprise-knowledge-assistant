# Enterprise Knowledge Assistant

A multi-source, ACL-aware enterprise RAG system built to be measured: it answers questions over
local files, SharePoint (via Microsoft Graph) and server sources, cites its sources, respects who
may see what, and reports evaluation, latency and cost numbers from real runs only.

> Status: **Phase 0 (architecture and skeleton)**. Only `/healthz` exists. See the phase table below.

## Quick start

```bash
docker compose --profile core up --build --wait
curl http://127.0.0.1:8000/healthz
docker compose --profile core down
```

Local development (Python 3.12, [uv](https://docs.astral.sh/uv/)):

```bash
uv sync
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
uv run pre-commit install --hook-type pre-commit --hook-type commit-msg
```

Windows laptop setup and the 8 GB memory rules: [docs/windows-setup.md](docs/windows-setup.md).

## Documents

- [docs/architecture.md](docs/architecture.md): components, query path, ACL enforcement points, eval flow
- [DECISIONS.md](DECISIONS.md): ADRs with rejected alternatives
- [RESULTS.md](RESULTS.md): every evaluation run with its configuration (none yet)
- [LEARNINGS.md](LEARNINGS.md): what broke and how it was fixed

## Phases

| Phase | Scope | Status |
|------:|-------|--------|
| 0 | Architecture, ADRs, skeleton, compose, CI | In review |
| 1 | Synthetic corpus and core pipeline on local files | Not started |
| 2 | Evaluation harness, golden set, baseline, judge calibration | Not started |
| 3 | Hybrid retrieval, RRF, reranker, ablations | Not started |
| 4 | API, OIDC auth, ACL at query time, Pinecone adapter | Not started |
| 5 | Semantic cache and cache evaluation | Not started |
| 6 | Connectors: SharePoint (mock Graph), SFTP/SMB, S3 | Not started |
| 7 | Observability, cost, audit log, dashboard, runbook | Not started |
| 8 | Security: injection, PII, OWASP LLM checklist | Not started |
| 9 | Delivery: Docker, Bicep, free-host demo | Not started |
| 10 | Documentation and demo script | Not started |

## Licence

MIT. Uses only public and synthetic data.
