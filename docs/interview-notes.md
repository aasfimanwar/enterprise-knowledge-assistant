# Interview notes

What to say about this project, with the evidence behind each claim and the things that went wrong.
Everything here points at a test, a recorded run or a decision record. If a claim has no pointer, do
not make it.

## The one-minute version

A question-answering system over company documents where the answer depends on who is asking. The
hard part is not retrieval, it is making sure access control holds at every step: when documents are
read from five different sources, when they are searched, when answers are cached, and when a model
is shown text that someone may have booby-trapped. It was built evaluation-first, so each choice
(hybrid search, no reranker, a refusal threshold, no semantic cache) has a number behind it.

## Decisions worth defending

1. **Access is enforced twice.** The vector store filters on the caller's exact access; then every
   hit is looked up in SQLite, the source of truth, and dropped if the access list disagrees. Text
   comes only from SQLite, so a poisoned or stale vector store cannot hand out text. Proof: zero
   leaks in 78 adversarial queries per retriever, and the same sweep run on an index built through
   each connector. (ADR-023; `test_acl_leaks`, `test_connectors_pipeline`.)
2. **Measure before adding parts.** Keyword search alone beat vector search on MRR (0.897 against
   0.857); combining them beat both (0.935); a cross-encoder reranker made first-place accuracy
   worse (0.876 against 0.901) at nineteen times the latency, so it ships off. (RESULTS.md.)
3. **Refuse on evidence, not on tone.** "Not enough evidence" comes from a threshold calibrated on
   the golden set, not from asking the model to be careful. (ADR-024.)
4. **Record and replay every model call.** CI is deterministic, free, and cannot leak a key, and any
   change to a prompt is visible as a changed request hash. (ADR-005.)
5. **A cache is a security feature before it is a speed feature.** Entries are scoped to exact
   access and index version, re-checked on every hit, and a failing cache is a miss. Then it was
   calibrated: 0 of 42 paraphrases would have been safe to reuse, so it reuses only identical
   questions. Building it and then declining to switch on the risky half is the point. (ADR-025.)
6. **Sanitise with ground truth.** The corpus plants personal data and injected instructions and
   records exactly where. The redactor matches those counts to the unit with zero false positives
   on 208 documents; the one planted payload no rule can catch (a false fact) is kept in the tests
   as a known gap. (ADR-028; `test_security_pipeline`.)
7. **An audit trail you can check.** Hash-chained records catch edits, deletions and reordering;
   the docs say plainly that cutting records off the end is invisible without a saved head hash.
   Each writer has its own chain because two processes appending to one chain would corrupt it.
   (ADR-027.)
8. **Connectors can only narrow.** A listing that fails part way raises instead of returning what it
   had, because the pipeline would treat the rest as deleted. No access list, no indexing.
   (ADR-026.)

## What went wrong, and what it taught

- **A low score blamed on the wrong thing.** First smoke run: answers scored badly and the first
  guess was truncation. They were complete. The real cause was a citation parser that did not read
  `[1, 2]`. Lesson: read the raw outputs before theorising.
- **Error 1010 from the model provider.** Not a bad key: Cloudflare was refusing Python's default
  `User-Agent`. A one-line fix once identified.
- **The judge model was retired** weeks before it was first called. Checking provider
  deprecations is now part of touching `config/llm.yaml`.
- **A partial recording committed to the repository** would have turned CI red, because CI replays
  committed recordings over the whole split. Caught by reading the commit list before pushing.
- **The first audit design would have forked its chain** the moment the CLI and the API wrote to the
  same folder. One chain per writer.
- **A "retrieval regression" that was the control working.** After sanitising, one planted fact
  stopped being found: the poisoned page it relied on no longer matched the question it was written
  to hijack. The test now asserts exactly that.
- **A dependency audit found a vulnerable transitive package** (`filelock`, 30 advisories, none in
  code this uses). Upgrading was one command; the check now runs weekly.

## Questions to expect

- *How do you know it does not leak?* Two independent checks per query, and a sweep that asks every
  restricted question as every user, on every retriever and every connector. The gap I would name:
  the leak tests cover documents, not personal data inside documents a user may read; that is what
  redaction is for, and it does not find names.
- *Why not use a framework?* Each stage has a measured alternative and a test; the pieces are small
  enough to read in an afternoon, and the interesting behaviour (access, refusal, recording) lives at
  the seams a framework hides.
- *What would you change with real data?* Move off free model tiers (providers may train on them),
  replace owner-signed tokens with the organisation's identity provider (two settings), run a
  second worker with a shared rate limiter, and evaluate on questions from real users, since the
  golden set is synthetic.
- *What is the biggest weakness?* A false statement in a document the user may read. No filter can
  tell it from a true one; the defence is who may write documents.
- *What does it cost?* Estimated per answer from list prices, in the audit trail and
  `eka audit summary`; both models run on free tiers today.

## What I would do next

Record the full generation evaluation and have a person grade the judge on 30 cases; deploy the
demo and fix what the first deployment teaches; run the SharePoint connector against a real tenant;
try a stronger embedder and re-run the cache calibration; add a reviewer step for documents that
trip the injection rules.
