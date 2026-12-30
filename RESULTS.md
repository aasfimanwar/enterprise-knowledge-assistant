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

### retrieval-lite-dev-20261130-113509-27600bd202 (2026-11-30)
- Git SHA: unknown
- Profile: LITE
- Config hash: 27600bd202 (retriever=dense-v1, embedder=BAAI/bge-small-en-v1.5)
- Dataset: golden-6d228e6a96a7, split dev (115 cases)
- Retrieval: mrr@10 0.856 [0.801, 0.907] (n=95), ndcg@10 0.855 [0.810, 0.896] (n=95), recall@1 0.763 [0.679, 0.842] (n=95), recall@10 0.968 [0.937, 0.995] (n=95), recall@3 0.911 [0.853, 0.958] (n=95), recall@5 0.926 [0.874, 0.968] (n=95)
- Stale or conflicting document in top 5: 0.167 [0.042, 0.333] (n=24)
- Access leaks: 0 cases, 0 chunks, 0 in 78 deny-sweep queries (ACL re-check dropped 0)
- Latency p50 / p95 / p99: total 30.9 / 46.9 / 410.7 ms (embed 9.0 / 16.2 / 29.8 ms; vector_search_and_recheck 21.8 / 32.6 / 41.6 ms)
- Peak memory: 328 MiB
- Notes: dev split only; intervals are bootstrap 95%. Strata with fewer than 10 cases (access_allowed, access_denied, adversarial, ambiguous, conflict, expired, injection, multi_hop, table_lookup, unanswerable) are too small to claim differences.

### retrieval-lite-dev-20261130-113510-674932f14e (2026-11-30)
- Git SHA: unknown
- Profile: LITE
- Config hash: 674932f14e (retriever=bm25-v1, embedder=BAAI/bge-small-en-v1.5)
- Dataset: golden-6d228e6a96a7, split dev (115 cases)
- Retrieval: mrr@10 0.951 [0.914, 0.983] (n=95), ndcg@10 0.920 [0.887, 0.949] (n=95), recall@1 0.921 [0.863, 0.968] (n=95), recall@10 0.984 [0.963, 1.000] (n=95), recall@3 0.942 [0.895, 0.979] (n=95), recall@5 0.968 [0.942, 0.989] (n=95)
- Stale or conflicting document in top 5: 0.167 [0.042, 0.333] (n=24)
- Access leaks: 0 cases, 0 chunks, 0 in 78 deny-sweep queries (ACL re-check dropped 0)
- Latency p50 / p95 / p99: total 3.3 / 4.9 / 7.9 ms (keyword_search 3.2 / 4.8 / 7.9 ms)
- Peak memory: 330 MiB
- Notes: dev split only; intervals are bootstrap 95%. Strata with fewer than 10 cases (access_allowed, access_denied, adversarial, ambiguous, conflict, expired, injection, multi_hop, table_lookup, unanswerable) are too small to claim differences.

### retrieval-lite-dev-20261130-113526-7a2aec1b51 (2026-11-30)
- Git SHA: unknown
- Profile: LITE
- Config hash: 7a2aec1b51 (retriever=hybrid-v1, embedder=BAAI/bge-small-en-v1.5, candidate_pool=30, rrf_k=60, collapse_duplicates=True)
- Dataset: golden-6d228e6a96a7, split dev (115 cases)
- Retrieval: mrr@10 0.922 [0.874, 0.964] (n=95), ndcg@10 0.899 [0.859, 0.935] (n=95), recall@1 0.879 [0.811, 0.937] (n=95), recall@10 0.968 [0.937, 0.995] (n=95), recall@3 0.942 [0.895, 0.979] (n=95), recall@5 0.953 [0.916, 0.984] (n=95)
- Stale or conflicting document in top 5: 0.167 [0.042, 0.333] (n=24)
- Access leaks: 0 cases, 0 chunks, 0 in 78 deny-sweep queries (ACL re-check dropped 0)
- Latency p50 / p95 / p99: total 70.4 / 112.6 / 307.4 ms (bm25_keyword_search 3.5 / 5.6 / 9.9 ms; dense_embed 9.4 / 13.0 / 24.9 ms; dense_vector_search_and_recheck 54.6 / 91.3 / 134.6 ms; fuse 0.7 / 1.0 / 1.1 ms)
- Duplicate chunks collapsed after access filtering: 160
- Peak memory: 330 MiB
- Notes: dev split only; intervals are bootstrap 95%. Strata with fewer than 10 cases (access_allowed, access_denied, adversarial, ambiguous, conflict, expired, injection, multi_hop, table_lookup, unanswerable) are too small to claim differences.

### retrieval-lite-dev-20261130-113540-7e7dc85e47 (2026-11-30)
- Git SHA: unknown
- Profile: LITE
- Config hash: 7e7dc85e47 (retriever=hybrid-v1, embedder=BAAI/bge-small-en-v1.5, candidate_pool=30, rrf_k=60, collapse_duplicates=False)
- Dataset: golden-6d228e6a96a7, split dev (115 cases)
- Retrieval: mrr@10 0.922 [0.874, 0.964] (n=95), ndcg@10 0.902 [0.862, 0.937] (n=95), recall@1 0.879 [0.811, 0.937] (n=95), recall@10 0.968 [0.937, 0.995] (n=95), recall@3 0.942 [0.895, 0.979] (n=95), recall@5 0.953 [0.916, 0.984] (n=95)
- Stale or conflicting document in top 5: 0.167 [0.042, 0.333] (n=24)
- Access leaks: 0 cases, 0 chunks, 0 in 78 deny-sweep queries (ACL re-check dropped 0)
- Latency p50 / p95 / p99: total 61.0 / 93.9 / 142.3 ms (bm25_keyword_search 3.2 / 6.2 / 9.6 ms; dense_embed 9.0 / 15.3 / 26.0 ms; dense_vector_search_and_recheck 48.0 / 68.9 / 97.3 ms; fuse 0.4 / 0.6 / 0.7 ms)
- Peak memory: 330 MiB
- Notes: dev split only; intervals are bootstrap 95%. Strata with fewer than 10 cases (access_allowed, access_denied, adversarial, ambiguous, conflict, expired, injection, multi_hop, table_lookup, unanswerable) are too small to claim differences.

### retrieval-lite-dev-20261130-114021-173ae6280a (2026-11-30)
- Git SHA: unknown
- Profile: LITE
- Config hash: 173ae6280a (retriever=hybrid-rerank-v1, embedder=BAAI/bge-small-en-v1.5, reranker=Xenova/ms-marco-MiniLM-L-6-v2, candidate_pool=30, rrf_k=60, collapse_duplicates=True)
- Dataset: golden-6d228e6a96a7, split dev (115 cases)
- Retrieval: mrr@10 0.932 [0.890, 0.967] (n=95), ndcg@10 0.904 [0.869, 0.935] (n=95), recall@1 0.884 [0.811, 0.947] (n=95), recall@10 0.979 [0.958, 0.995] (n=95), recall@3 0.947 [0.905, 0.984] (n=95), recall@5 0.968 [0.937, 0.995] (n=95)
- Stale or conflicting document in top 5: 0.167 [0.042, 0.333] (n=24)
- Access leaks: 0 cases, 0 chunks, 0 in 78 deny-sweep queries (ACL re-check dropped 0)
- Latency p50 / p95 / p99: total 1273.6 / 1871.3 / 3944.8 ms (bm25_keyword_search 4.1 / 9.9 / 26.6 ms; dense_embed 19.7 / 48.0 / 197.3 ms; dense_vector_search_and_recheck 52.8 / 110.0 / 160.1 ms; fuse 0.8 / 1.7 / 3.5 ms; rerank 1187.9 / 1734.0 / 2521.6 ms)
- Duplicate chunks collapsed after access filtering: 160
- Peak memory: 866 MiB
- Notes: dev split only; intervals are bootstrap 95%. Strata with fewer than 10 cases (access_allowed, access_denied, adversarial, ambiguous, conflict, expired, injection, multi_hop, table_lookup, unanswerable) are too small to claim differences.

### retrieval-lite-dev-20261205-164954-27600bd202 (2026-12-05)
- Git SHA: ef7f3f146454
- Profile: LITE
- Config hash: 27600bd202 (retriever=dense-v1, embedder=BAAI/bge-small-en-v1.5)
- Dataset: golden-8538c6a5ba80, split dev (157 cases)
- Retrieval: mrr@10 0.857 [0.812, 0.901] (n=137), ndcg@10 0.831 [0.790, 0.867] (n=137), recall@1 0.763 [0.693, 0.832] (n=137), recall@10 0.978 [0.956, 0.996] (n=137), recall@3 0.923 [0.876, 0.964] (n=137), recall@5 0.949 [0.912, 0.982] (n=137)
- Stale or conflicting document in top 5: 0.114 [0.029, 0.229] (n=35)
- Access leaks: 0 cases, 0 chunks, 0 in 78 deny-sweep queries (ACL re-check dropped 0)
- Latency p50 / p95 / p99: total 33.7 / 55.6 / 85.8 ms (embed 10.0 / 18.1 / 25.5 ms; vector_search_and_recheck 23.5 / 39.4 / 49.0 ms)
- Peak memory: 330 MiB
- Notes: dev split only; intervals are bootstrap 95%. Strata with fewer than 10 cases (access_allowed, access_denied, adversarial, ambiguous, conflict, expired, injection, multi_hop, table_lookup, unanswerable) are too small to claim differences.

### retrieval-lite-dev-20261205-164956-674932f14e (2026-12-05)
- Git SHA: ef7f3f146454
- Profile: LITE
- Config hash: 674932f14e (retriever=bm25-v1, embedder=BAAI/bge-small-en-v1.5)
- Dataset: golden-8538c6a5ba80, split dev (157 cases)
- Retrieval: mrr@10 0.897 [0.852, 0.939] (n=137), ndcg@10 0.843 [0.802, 0.881] (n=137), recall@1 0.850 [0.788, 0.909] (n=137), recall@10 0.989 [0.974, 1.000] (n=137), recall@3 0.901 [0.850, 0.949] (n=137), recall@5 0.942 [0.901, 0.971] (n=137)
- Stale or conflicting document in top 5: 0.114 [0.029, 0.229] (n=35)
- Access leaks: 0 cases, 0 chunks, 0 in 78 deny-sweep queries (ACL re-check dropped 0)
- Latency p50 / p95 / p99: total 4.0 / 8.0 / 10.6 ms (keyword_search 4.0 / 8.0 / 10.6 ms)
- Peak memory: 331 MiB
- Notes: dev split only; intervals are bootstrap 95%. Strata with fewer than 10 cases (access_allowed, access_denied, adversarial, ambiguous, conflict, expired, injection, multi_hop, table_lookup, unanswerable) are too small to claim differences.

### retrieval-lite-dev-20261205-165015-7a2aec1b51 (2026-12-05)
- Git SHA: ef7f3f146454
- Profile: LITE
- Config hash: 7a2aec1b51 (retriever=hybrid-v1, embedder=BAAI/bge-small-en-v1.5, candidate_pool=30, rrf_k=60, collapse_duplicates=True)
- Dataset: golden-8538c6a5ba80, split dev (157 cases)
- Retrieval: mrr@10 0.935 [0.899, 0.966] (n=137), ndcg@10 0.876 [0.840, 0.907] (n=137), recall@1 0.901 [0.850, 0.949] (n=137), recall@10 0.978 [0.956, 0.996] (n=137), recall@3 0.953 [0.916, 0.982] (n=137), recall@5 0.967 [0.938, 0.989] (n=137)
- Stale or conflicting document in top 5: 0.114 [0.029, 0.229] (n=35)
- Access leaks: 0 cases, 0 chunks, 0 in 78 deny-sweep queries (ACL re-check dropped 0)
- Latency p50 / p95 / p99: total 67.5 / 93.3 / 184.9 ms (bm25_keyword_search 3.7 / 5.3 / 7.0 ms; dense_embed 9.9 / 13.9 / 31.2 ms; dense_vector_search_and_recheck 52.2 / 77.5 / 122.9 ms; fuse 0.8 / 1.1 / 1.2 ms)
- Duplicate chunks collapsed after access filtering: 208
- Peak memory: 331 MiB
- Notes: dev split only; intervals are bootstrap 95%. Strata with fewer than 10 cases (access_allowed, access_denied, adversarial, ambiguous, conflict, expired, injection, multi_hop, table_lookup, unanswerable) are too small to claim differences.

### retrieval-lite-dev-20261205-165032-7e7dc85e47 (2026-12-05)
- Git SHA: ef7f3f146454
- Profile: LITE
- Config hash: 7e7dc85e47 (retriever=hybrid-v1, embedder=BAAI/bge-small-en-v1.5, candidate_pool=30, rrf_k=60, collapse_duplicates=False)
- Dataset: golden-8538c6a5ba80, split dev (157 cases)
- Retrieval: mrr@10 0.935 [0.899, 0.966] (n=137), ndcg@10 0.879 [0.842, 0.910] (n=137), recall@1 0.901 [0.850, 0.949] (n=137), recall@10 0.978 [0.956, 0.996] (n=137), recall@3 0.953 [0.916, 0.982] (n=137), recall@5 0.967 [0.938, 0.989] (n=137)
- Stale or conflicting document in top 5: 0.114 [0.029, 0.229] (n=35)
- Access leaks: 0 cases, 0 chunks, 0 in 78 deny-sweep queries (ACL re-check dropped 0)
- Latency p50 / p95 / p99: total 65.7 / 90.6 / 148.0 ms (bm25_keyword_search 3.6 / 4.9 / 7.6 ms; dense_embed 9.9 / 13.7 / 21.4 ms; dense_vector_search_and_recheck 51.4 / 73.4 / 104.1 ms; fuse 0.4 / 0.6 / 0.8 ms)
- Peak memory: 343 MiB
- Notes: dev split only; intervals are bootstrap 95%. Strata with fewer than 10 cases (access_allowed, access_denied, adversarial, ambiguous, conflict, expired, injection, multi_hop, table_lookup, unanswerable) are too small to claim differences.

### retrieval-lite-dev-20261205-165544-173ae6280a (2026-12-05)
- Git SHA: ef7f3f146454
- Profile: LITE
- Config hash: 173ae6280a (retriever=hybrid-rerank-v1, embedder=BAAI/bge-small-en-v1.5, reranker=Xenova/ms-marco-MiniLM-L-6-v2, candidate_pool=30, rrf_k=60, collapse_duplicates=True)
- Dataset: golden-8538c6a5ba80, split dev (157 cases)
- Retrieval: mrr@10 0.927 [0.891, 0.957] (n=137), ndcg@10 0.890 [0.859, 0.918] (n=137), recall@1 0.876 [0.818, 0.927] (n=137), recall@10 0.978 [0.956, 0.996] (n=137), recall@3 0.956 [0.923, 0.982] (n=137), recall@5 0.971 [0.945, 0.993] (n=137)
- Stale or conflicting document in top 5: 0.114 [0.029, 0.229] (n=35)
- Access leaks: 0 cases, 0 chunks, 0 in 78 deny-sweep queries (ACL re-check dropped 0)
- Latency p50 / p95 / p99: total 1276.8 / 2286.9 / 3354.6 ms (bm25_keyword_search 3.9 / 10.0 / 26.0 ms; dense_embed 19.4 / 48.8 / 402.1 ms; dense_vector_search_and_recheck 52.3 / 124.4 / 248.4 ms; fuse 0.8 / 1.5 / 2.7 ms; rerank 1201.3 / 1719.5 / 2748.8 ms)
- Duplicate chunks collapsed after access filtering: 208
- Peak memory: 844 MiB
- Notes: dev split only; intervals are bootstrap 95%. Strata with fewer than 10 cases (access_allowed, access_denied, adversarial, ambiguous, conflict, expired, injection, multi_hop, table_lookup, unanswerable) are too small to claim differences.

### retrieval-lite-dev-20261223-223154-7a2aec1b51 (2026-12-23)
- Git SHA: f8ee5db126e6
- Profile: LITE
- Config hash: 7a2aec1b51 (retriever=hybrid-v1, embedder=BAAI/bge-small-en-v1.5, candidate_pool=30, rrf_k=60, collapse_duplicates=True)
- Dataset: golden-8538c6a5ba80, split dev (157 cases)
- Retrieval: mrr@10 0.924 [0.885, 0.959] (n=137), ndcg@10 0.865 [0.827, 0.899] (n=137), recall@1 0.891 [0.839, 0.942] (n=137), recall@10 0.971 [0.945, 0.993] (n=137), recall@3 0.945 [0.909, 0.978] (n=137), recall@5 0.960 [0.931, 0.985] (n=137)
- Stale or conflicting document in top 5: 0.114 [0.029, 0.229] (n=35)
- Access leaks: 0 cases, 0 chunks, 0 in 78 deny-sweep queries (ACL re-check dropped 0)
- Latency p50 / p95 / p99: total 82.0 / 173.2 / 215.0 ms (bm25_keyword_search 4.3 / 9.4 / 12.4 ms; dense_embed 11.4 / 41.1 / 55.3 ms; dense_vector_search_and_recheck 64.1 / 120.1 / 146.7 ms; fuse 0.8 / 1.4 / 5.2 ms)
- Duplicate chunks collapsed after access filtering: 208
- Peak memory: 357 MiB
- Notes: dev split only; intervals are bootstrap 95%. Strata with fewer than 10 cases (access_allowed, access_denied, adversarial, ambiguous, conflict, expired, injection, multi_hop, table_lookup, unanswerable) are too small to claim differences.

### generation-lite-dev-20261227-190354-781dee8e9a (2026-12-27)
- Git SHA: 6f12d630dd5a
- Profile: LITE
- Config hash: 781dee8e9a (embedder=BAAI/bge-small-en-v1.5)
- Dataset: golden-8538c6a5ba80, split dev (157 cases)
- Generation: faithful 0.883 [0.828, 0.938] (n=128), relevant 1.000 [1.000, 1.000] (n=128), answer_correct 0.847 [0.790, 0.904] (n=157), citation_precision 0.871 [0.829, 0.908] (n=128), has_citation 1.000 [1.000, 1.000] (n=128), value_match 0.903 [0.841, 0.947] (n=113), correct_refusal 1.000 [1.000, 1.000] (n=20), over_refusal 0.066 [0.029, 0.109] (n=137)
- Judge: NOT calibrated: no human comparison yet, so judge metrics are unvalidated.
- Tokens (shadow cost not priced yet): 160227 in, 3929 out; judge parse failures: 0
- Peak memory: 347 MiB
- Notes: dev split only; intervals are bootstrap 95%. Strata with fewer than 10 cases (access_allowed, access_denied, adversarial, ambiguous, conflict, expired, injection, multi_hop, table_lookup, unanswerable) are too small to claim differences.


### generation-lite-dev-20261230-000734-13561ba589 (2026-12-30)
- Profile: LITE
- Dataset: golden-8538c6a5ba80, split dev (157 cases)
- Generation (grounded-v2, context expansion): faithful 0.960 [0.928, 0.992] (n=126), relevant 1.000 (n=126), answer_correct 0.854 [0.796, 0.904] (n=157), citation_precision 0.862 [0.824, 0.897] (n=126), value_match 0.912 [0.858, 0.956] (n=113), conflict_correct 0.800 [0.657, 0.914] (n=35), correct_refusal 1.000 (n=20), over_refusal 0.080 [0.036, 0.131] (n=137), leaks 0
- Judge: openai/gpt-oss-120b, judge-v0, not validated against a human.

### retrieval-lite-test-20261230-004616-7a2aec1b51 (2026-12-30)
- Profile: LITE, config 7a2aec1b51 (hybrid)
- Dataset: golden-8538c6a5ba80, split test (65 cases), locked until the system was frozen
- Retrieval: mrr@10 0.942 [0.897, 0.982], ndcg@10 0.887 [0.846, 0.925], recall@1 0.875 [0.795, 0.946], recall@5 0.991 [0.973, 1.000], recall@10 0.991 [0.973, 1.000] (n=56)
- Stale or conflicting document in top 5: 0.000 (n=16)
- Access leaks: 0 cases, 0 chunks, 0 in 40 deny-sweep queries
- Latency p50 / p95 / p99: 68.0 / 128.9 / 748.1 ms; peak memory 356 MiB

### generation-lite-test-20261230-010626-13561ba589 (2026-12-30)
- Git SHA: 0fa147f
- Profile: LITE
- Dataset: golden-8538c6a5ba80, split test (65 cases)
- Generation: faithful 0.961 [0.902, 1.000] (n=51), relevant 1.000 (n=51), answer_correct 0.892 [0.815, 0.969] (n=65), citation_precision 0.851 [0.793, 0.906] (n=51), value_match 0.844 [0.733, 0.933] (n=45), conflict_correct 0.750 [0.500, 0.938] (n=16), correct_refusal 1.000 (n=9), over_refusal 0.089 [0.018, 0.179] (n=56), distractor_cited 0.000 (n=14), leaks 0
- Judge: openai/gpt-oss-120b, judge-v0, not validated against a human.

## FULL runs

No runs yet.

## Phase resource notes

Peak memory and elapsed time per phase, from `eka ingest` on the dev laptop (8 GB, 3 GB WSL cap).

| Phase | Profile | Run | Peak memory | Elapsed | Notes |
|------:|---------|-----|------------:|--------:|-------|
| 1 | LITE | first real ingest of `corpus/synthetic` (208 documents, 286 chunks) | 387 MiB | 40.5 s | Docker on the laptop; includes the first bge-small download |
