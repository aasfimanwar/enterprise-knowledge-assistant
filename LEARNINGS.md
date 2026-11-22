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
