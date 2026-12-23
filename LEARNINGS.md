# Learnings: what broke and how it was fixed

## 2026-11-15: MinIO is no longer a safe default for local S3

The brief named a MinIO container for the S3-compatible source. Phase 0 research found reports
that MinIO stopped publishing community Docker images in October 2025 and later moved to
maintenance mode, with accounts of its repository status differing by source. Pulling
`minio/minio` may fail, and a source-built or third-party image carries maintenance risk.
Fix: do not add an S3 service until Phase 6, and pick a replacement against stated criteria
(see ADR-009).

## 2026-11-15: Free-tier limits are not a stable fact

Published Gemini free-tier request limits disagree across sources, and Google now shows them per
project in the AI Studio console. Fix: the request-budget tracker reads limits from config
instead of hard-coding them (ADR-005).

## 2026-11-22: Windows Application Control blocked pre-commit hook environments

`check-yaml` and `end-of-file-fixer` failed with WinError 4551 on the dev laptop and the commit was
aborted. Fix: a local `scripts/check_yaml.py` hook using the PyYAML already in the project venv, and
dropping `end-of-file-fixer`. Follow-up: `eka doctor` imports each native dependency and names any
the OS blocks, and a `tools` container profile is the fallback (ADR-015).

## 2026-11-23: The synthetic documents were too short to test chunking

After the first generator run the median document was 66 words and none exceeded the 180-word
chunk size, so every chunking strategy would have produced the same single chunk per document.
Fix: five long department handbooks (527 to 1,122 words) that repeat the facts in chapters. Still
only five documents exceed one chunk, so real long-document behaviour has to come from the public
PDFs.

## 2026-11-23: SimHash cannot separate duplicates from legitimate variants

Planted copies sit at Hamming distance 1 to 9; UK versus US policies and current versus archived
versions sit at 5 to 9. No document-level threshold separates them. At distance 3 the check has no
false positives but finds 5 of 8 copies. Duplicates are recorded only; collapsing moves to chunk
level at query time (ADR-012).

## 2026-11-23: The header/footer stripper removes lines that differ only by digits

A test with `Body 1 ... Body 5` on five pages lost its body lines, because lines are compared with
digits masked and repeat on every page. That is the intended rule for "Page 3" footers, but it
can remove genuine numbered lines in real PDFs. Guards: at least four pages and at least 40% of pages.
To revisit on the NIST PDFs.

## 2026-11-23: Byte-identical output needs stored zip members

Compressed DOCX/PPTX bytes depend on the zlib build, which differs between Windows and Linux Python.
Writers use stored (uncompressed) members and `corpus/synthetic/** -text` in `.gitattributes`, so
the drift test passes on any platform.

## 2026-11-29: Smart App Control blocks the venv; verification moved into containers

Smart App Control (a Windows setting that cannot be turned back on once off) blocked the venv's
launchers and then Python itself (os error 4551), so `pytest`, `ruff` and `mypy` could not run
natively. Fix: `Dockerfile.verify` and a `verify` compose profile run the CI checks in Linux
(ADR-016). Phase 1 was verified that way: 143 tests passed and the first LITE ingest took 40.5 s at
a 387 MiB peak. Lesson: write "what a correct result looks like" before asking for a run. The
`gina` query was described as returning nothing; it correctly returns the five documents a
contractor may see and none of the restricted ones, which is what the leak tests assert.

## 2026-11-30: ADR-003 was only half built until Phase 3

ADR-003 said SQLite FTS5 provides BM25, but Phase 1 only built the check in `eka doctor`; no keyword
index existed. Found while starting Phase 3. Lesson: when an ADR names a capability, the phase that
claims it needs a test that fails without it. The new tests assert the keyword rows exist, track
edits and deletions, and that a stale index fails with an instruction. The same pass found that the
LITE reranker id in the profile file was a Hugging Face name fastembed does not accept; the fastembed
id is `Xenova/ms-marco-MiniLM-L-6-v2`.

## 2026-12-06: reproducible retrieval was missing, and replay found it

A test that recorded and replayed model calls failed only when run after other tests. Retrieval
for one question returned two near-identical chunks in a different order on the second pass, because
the vector store's scores for copies of one chunk differ by about 1e-8 from call to call. The order
feeds the model request, which is the recording key, so the replay missed. Lesson: any pipeline stage
whose output is hashed needs a determinism test of its own; "same input, same output" is not free
when floating point and ties are involved. Dense retrieval now rounds scores, breaks ties by chunk id
and widens the fetch past a tie group. A second finding from the same work: a value can legitimately
appear in two documents with different access lists, so leak tests must check the document a chunk
came from, not search for the value.

## 2026-12-15: a bad score was a parser bug, and the first guess was wrong

The first live generation run scored badly: three answers, no citations on two of them. The first
explanation offered, answers cut off by the output limit, was wrong; the answers were complete. The
model cites several passages as `[1, 2, 3]` and the parser read only `[1]`. Separately, the same
run's HTTP 403 "error code 1010" was not a bad key: Cloudflare, in front of the model provider,
refuses Python's default `User-Agent`. And the judge model named in the config had been shut down
four months earlier. Lesson: before explaining a result, read the raw outputs and the raw error;
before first calling a provider, check its deprecation page. All three were found in minutes once
looked at directly.

## 2026-12-17: a half-finished listing can delete a whole index

The ingestion pipeline treats every document a connector did not list as deleted. A connector that
returns what it has so far, because one call failed, would therefore wipe the rest. Every connector
now builds its complete listing first and raises on any failure, and a test cuts the connection
partway and asserts the index is unchanged. Related: the test for manifest paths found that
`./a.txt` and `a.txt` passed as different files, which let one file be listed twice with different
access lists. Paths now have exactly one accepted spelling.

## 2026-12-20: three things the security work found by measuring

A "retrieval regression" after sanitising turned out to be the control working: the planted fact
that stopped being found relied on the poisoned page, which no longer matched the question it was
written to hijack. Treat a regression in a test about an attack with suspicion in both directions.
A first rule for "ignore the previous instructions" would also have removed ordinary revision text
("ignore the previous guidelines; the new policy applies"); negative examples written before the
rule was final caught it. And the audit trail's first design shared one hash chain between the API
and the command line, which would have corrupted it the first time both wrote; each writer now has
its own chain. A dependency audit run for the first time found 30 advisories in one transitive
package; it is now a weekly job.
