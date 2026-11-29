# Results

Every evaluation run is logged here with its configuration. Only numbers produced by actual runs
appear in this file. LITE and FULL profile results are kept in separate tables and never mixed.

## Entry template

```
### <run-id> (<YYYY-MM-DD>)
- Git SHA:
- Profile: LITE | FULL
- Config hash / diff vs previous run:
- Dataset: <golden set version>, split dev | test
- Retrieval: recall@k, MRR, nDCG (with 95% CI)
- Generation: faithfulness, answer relevance, citation accuracy, correct-refusal rate (with 95% CI)
- Cache (if enabled): exact hit, semantic hit, false-hit, stale-hit rates
- Latency: p50 / p95 / p99 per stage, time-to-first-token
- Shadow cost per request:
- Peak memory:
- Notes / caveats:
```

## LITE runs

### retrieval-lite-dev-20261129-182747-27600bd202 (2026-11-29)
- Git SHA: unknown
- Profile: LITE
- Config hash: 27600bd202 (BAAI/bge-small-en-v1.5)
- Dataset: golden-6d228e6a96a7, split dev (115 cases)
- Retrieval: mrr@10 0.856 [0.801, 0.907] (n=95), ndcg@10 0.855 [0.810, 0.896] (n=95), recall@1 0.763 [0.679, 0.842] (n=95), recall@10 0.968 [0.937, 0.995] (n=95), recall@3 0.911 [0.853, 0.958] (n=95), recall@5 0.926 [0.874, 0.968] (n=95)
- Stale or conflicting document in top 5: 0.167 [0.042, 0.333] (n=24)
- Access leaks: 0 cases, 0 chunks, 0 in 78 deny-sweep queries (ACL re-check dropped 0)
- Latency p50 / p95 / p99: embed 10.5 / 17.6 / 36.9 ms; search and ACL re-check 24.8 / 44.4 / 54.0 ms; total 35.6 / 58.5 / 100.7 ms
- Peak memory: 329 MiB
- Notes: dev split only; intervals are bootstrap 95%. Strata with fewer than 10 cases (access_allowed, access_denied, adversarial, ambiguous, conflict, expired, injection, multi_hop, table_lookup, unanswerable) are too small to claim differences.


## FULL runs

No runs yet.

## Phase resource notes

Peak memory and elapsed time per phase, from `eka ingest` on the dev laptop (8 GB, 3 GB WSL cap).

| Phase | Profile | Run | Peak memory | Elapsed | Notes |
|------:|---------|-----|------------:|--------:|-------|
| 1 | LITE | first real ingest of `corpus/synthetic` (208 documents, 286 chunks) | 387 MiB | 40.5 s | Docker on the laptop; includes the first bge-small download |
