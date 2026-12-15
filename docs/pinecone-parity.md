# Pinecone parity check (manual, ADR-023)

CI never calls Pinecone. Run this by hand after changing the adapter, the filter or the metadata.

1. Create a Pinecone Starter account and note the limits shown (ADR-001).
2. In the console create an index: name `eka-lite`, **serverless**, **dense**, dimension **384**,
   metric **cosine**, no integrated embedding model.
3. Put `EKA_PINECONE_API_KEY=...` in `.env`.
4. Build the CLI image and make sure the local index is current:

       docker compose --profile tools build cli
       docker compose --profile tools run --rm cli ingest --profile lite --corpus corpus/synthetic

5. Copy it to Pinecone. This **replaces** everything in the `manual` namespace:

       docker compose --profile tools run --rm cli pinecone push --profile lite

6. Compare:

       docker compose --profile tools run --rm cli pinecone parity --profile lite --limit 2
       docker compose --profile tools run --rm cli pinecone parity --profile lite

Pass means: `PARITY PASS`, with leaks 0, remote filter misses 0, mismatches 0 and stale hits 0.

- **Leaks or remote filter misses above 0** is a failure of access control. Stop and investigate.
- **Stale hits** mean the namespace and SQLite disagree. Push again, wait a minute, rerun.
- **Mismatches** with no leaks can be a near-tie at the cut-off, because hosted scores differ
  slightly from local ones. Look at the listed cases before accepting any.

Record the date, counts and the console's limits in `RESULTS.md`.
