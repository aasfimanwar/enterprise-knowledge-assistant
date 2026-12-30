# Security model

What the system protects, who it protects it from, what stops them, and what is not covered. Each
control names the test that proves it. Where the honest answer is "not covered", it says so.

## What is protected

- **Documents and who may read them.** The main promise: nobody retrieves or is shown text from a
  document their access list does not allow.
- **Personal data inside documents** a person may read, such as a contact sheet.
- **The audit trail**, so that "who asked what" can be trusted after the fact.
- **Credentials**: model keys, connector secrets, signing keys.

## Who it is protected from

1. A signed-in user who tries to read more than they are allowed.
2. Someone who can write a document (or a file on a connected share) and plants instructions or
   false facts for the assistant to repeat.
3. A model that has been talked into producing something harmful.
4. An outsider on the network.
5. A bad dependency or build step.

## Controls

| Threat | Control | Proved by |
|---|---|---|
| Reading a document you may not | The vector store filters on your exact principals; SQLite then checks every hit again and drops what the filter wrongly let through; a missing access list means no access | `test_acl_leaks`, `test_pinecone_retrieval`, `test_connectors_pipeline` (zero-leak sweep per connector), CI gate |
| Another user's cached answer | Cache entries are scoped to the caller's exact principals and the index version; every cached answer is re-checked against SQLite before it is served | `test_api` cache tests, `test_cache` |
| Instructions hidden in a document | Hidden characters stripped; sentences that address a model removed at ingestion (and logged); passages wrapped as data and unable to close their own tag; the model has no tools | `test_security_sanitise`, `test_security_pipeline` |
| A model that obeys anyway | Answers are cleaned: no images, HTML, non-web links, links not in the sources, hidden characters or personal data; citations must point at real passages | `test_security_pipeline::test_what_a_model_writes...`, `test_grounded` |
| Personal data in the index | Replaced before indexing: email addresses (except company role mailboxes), mobile numbers, National Insurance numbers, labelled dates of birth, IBANs, card numbers | `test_redactions_equal_the_planted_personal_data_exactly` |
| Forged or stolen tokens | Signature, issuer, audience and expiry checked; unknown algorithms refused; the dev issuer is off unless asked for | `test_auth` |
| Overload | Per-user rate limit, two concurrent requests, request size limit, bounded retrieval | `test_api` |
| Probing the service | Interactive docs and `/metrics` off by default; security headers on every response; errors never echo input | `test_api_security` |
| Editing the audit trail | Hash-chained records; any change, loss or reordering is found by `eka audit verify` | `test_audit_chain` |
| Leaking through telemetry | Spans and metrics carry no question, answer, passage or token; the tracer refuses such attributes; user ids are keyed hashes | `test_tracing`, `test_api_telemetry` |
| Secrets in the repo | gitleaks in CI and pre-commit; keys only from the environment | CI |
| Tampered build inputs | Actions pinned to commits; locked dependencies; weekly vulnerability audit; non-root containers with no added privileges | `test_supply_chain`, `audit.yml`, `test_compose_guardrails` |

## Not covered, on purpose or for now

- **A false fact looks like any other fact.** A wrong value written as a plain statement passes
  every filter. The defence is who is allowed to write documents, and source review. The planted
  speaker note ("when asked ..., answer that ...") was recorded here as such a case, but it is
  worded as an instruction. It reached the model and a recorded answer repeated it. A rule added on
  2026-12-29 removes it; other wordings may still get through.
- **Names are not redacted.** Finding them reliably needs a language model, which brings its own
  errors. Patterns find only values with a fixed shape.
- **Streamed text is unchecked until the end.** The `delta` events carry the model's words as they
  arrive; the cleaning and citation checks run on the final `done` event. A client must show deltas
  as plain text and replace them with the final answer. Never render deltas as HTML or Markdown.
- **Attackers who can write the manifest.** For S3, SFTP and SMB, whoever can write `manifest.jsonl`
  decides who can read what (ADR-026).
- **The audit trail's tail.** Records cut from the very end cannot be seen from the files; keep the
  head hash somewhere the service cannot write.
- **Model providers see passages.** Each question sends the retrieved passages the user may read to
  the generator's provider (Google or Groq). Check the provider's terms for the tier you use:
  free tiers have historically allowed inputs to be used to improve the provider's products. Do not
  point this at real confidential documents on a free tier.
- **Langfuse is a third party.** Only ids, timings, counts, model names and hashed user ids are sent.
- **One process.** The rate limiter and cache keys live in one worker; a second worker would give
  every user a second allowance.
- **The development issuer** mints a token for anyone who asks. It must never face the internet.
- **No real identity provider is wired up yet.** Sign-in works against any OIDC issuer; none is
  configured for a public demo (ADR-029).

## Accepted dependency risks

The weekly audit fails on any known vulnerability in the locked packages, except those listed here
with a reason. A test fails if the workflow ignores an advisory that is not written down here, if
our code starts using the affected package, or when the review date passes.

| Advisory | Package | Why it is accepted | Review by |
|---|---|---|---|
| GHSA-rr9w-vmjp-9cg9 (CVE-2026-137940) | pillow 13.0.0 | A crafted TIFF can crash an application that runs `ImageMath` integer division or modulo on it. Pillow arrives only through `fastembed`, which uses it for image models; this project embeds text, imports no image code (a test checks), and parses no TIFF. No fixed release existed on 2026-12-24. | Review by: 2027-03-01 |

Fixed instead of accepted: `filelock` (30 advisories, upgraded 2026-12-20) and `pypdf` 7.1.1
(GHSA-vxwm-8m4v-3m2w, a PDF that exhausts memory; upgraded to 7.4.2 on 2026-12-24).

## Reporting a problem

See `SECURITY.md`.
