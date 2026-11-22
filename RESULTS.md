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

No runs yet.

## FULL runs

No runs yet.
