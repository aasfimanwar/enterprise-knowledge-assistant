# Architecture (Phase 0)

Status: Phases 1 to 3 are built (ingestion, dense and hybrid retrieval, evaluation harness, record/replay
LLM layer); everything else is design, labelled with the phase that builds it. Decisions and rejected alternatives live in
[DECISIONS.md](../DECISIONS.md).

## 1. Components

```mermaid
flowchart LR
  subgraph SRC["Sources (Phases 1 and 6)"]
    LF["Local files"]
    SP["SharePoint via Graph<br/>mock server, real mode behind a flag"]
    SV["SFTP / SMB / S3-compatible"]
  end

  subgraph ING["Ingestion (Phase 1)"]
    CON["Connectors<br/>one document model + ACL"]
    PRS["Parse, clean, PII redact"]
    CHK["Chunk<br/>fixed, recursive, structure-aware, parent-child"]
    EMB["Embed<br/>pinned model per profile"]
  end

  subgraph STO["Stores"]
    VS[("Vector store<br/>Pinecone or local adapter")]
    KW[("Keyword index<br/>SQLite FTS5, proposed")]
    OPS[("Operational state<br/>sync state, DLQ, audit log")]
    RD[("Redis Stack<br/>exact + semantic cache")]
  end

  subgraph QRY["Query service (Phases 3 to 5)"]
    API["FastAPI + OIDC/JWT"]
    RET["Hybrid retrieval<br/>dense + BM25 + RRF"]
    RRK["Cross-encoder rerank"]
    GEN["Grounded generation<br/>citations, refusal threshold"]
  end

  LLM["LLM providers<br/>Gemini, Groq, Ollama, stubs"]
  OBS["OpenTelemetry to Langfuse Cloud"]

  LF --> CON
  SP --> CON
  SV --> CON
  CON --> PRS --> CHK --> EMB
  EMB --> VS
  CHK --> KW
  CON --> OPS

  API --> RD
  API --> RET
  RET --> VS
  RET --> KW
  RET --> RRK --> GEN --> LLM
  GEN --> RD
  API -.-> OBS
  API -.-> OPS
```

## 2. Query path and ACL enforcement points

```mermaid
sequenceDiagram
  autonumber
  participant U as User
  participant A as API
  participant C as Cache (Redis)
  participant R as Retrieval
  participant V as Vector store
  participant K as BM25 (SQLite)
  participant L as LLM

  U->>A: question + token
  A->>A: validate JWT, derive ACL fingerprint
  A->>C: exact lookup (query, ACL fp, index/prompt/model versions)
  alt exact hit
    C-->>A: cached answer
  else miss
    A->>C: semantic lookup, partition = ACL fp
    alt semantic hit
      C-->>A: cached answer
      A->>A: re-verify user may see every cited doc
    else miss
      A->>R: retrieve(query, user ACL)
      R->>V: dense search with ACL filter
      R->>K: keyword search with ACL filter
      R->>R: RRF fusion, then rerank
      R->>R: re-verify ACL on final chunk set
      R->>L: grounded prompt within token budget
      L-->>A: streamed answer with citations
      A->>C: store answer + doc versions (not refusals)
    end
  end
  A-->>U: answer (SSE), audit log + trace written
```

### Where access control is enforced

| # | Point | Mechanism |
|---|-------|-----------|
| 1 | Vector search | ACL metadata filter in the query, never in the prompt |
| 2 | Keyword search | ACL predicate in the same SQL query |
| 3 | Final chunk set | Re-check against the source-of-truth ACL (covers filter lag, e.g. a revoked permission) |
| 4 | Cache write | Entries partitioned by ACL fingerprint |
| 5 | Cache read | Re-verify the user may see every cited document |
| 6 | Audit log | Who asked, which chunks were retrieved and shown |

## 3. Evaluation and CI gating

```mermaid
flowchart LR
  G["Golden set (JSONL, versioned)<br/>stratified ~70/30 dev / test"] --> P["Pipeline under test"]
  P --> RM["Retrieval metrics<br/>recall@k, MRR, nDCG"]
  P --> GM["Generation metrics<br/>faithfulness, relevance, citation accuracy, refusal"]
  GM --> J["LLM judge<br/>different family from generator"]
  H["30 hand labels"] --> CAL["Judge calibration report"]
  J --> CAL
  RM --> REP["Report: two-run comparison<br/>paired bootstrap, CIs, config diff"]
  J --> REP
  REP --> RES["RESULTS.md<br/>profile recorded per entry"]

  subgraph CI["CI gate"]
    LIVE["Live and deterministic:<br/>retrieval, cache, ACL-leak"]
    REPLAY["Replay only: generation metrics<br/>hash miss = fail, re-record required"]
  end
  RM --> LIVE
  GM --> REPLAY
```

The test split stays locked until the final report; nothing is tuned on it.

## 4. Failure behaviour (to be implemented in the named phase)

| Failure | Intended behaviour | Phase |
|---------|--------------------|-------|
| Redis down | Fail open to the full pipeline | 5 |
| Vector store quota / 429 | Quota guard plus graceful handling, tested | 4 |
| Connector error | Retry, then dead-letter queue; sync state stays consistent | 6 |
| Weak evidence | Answer "not enough evidence" (calibrated threshold) | 3 |

## 5. Machine budget

Docker/WSL2 is capped near 3 GB; services run only when the phase needs them, through compose
profiles. `tests/unit/test_compose_guardrails.py` fails if a service has no memory cap or
profile, publishes a port beyond localhost, or a profile combination exceeds the budget.

## 6. Phase 1 as built: ingestion and baseline retrieval

```mermaid
flowchart LR
  MAN["manifest.jsonl<br/>ACL, version, series, region"] --> CON["LocalFilesConnector<br/>deny by default"]
  CON --> HASH["Read bytes, SHA-256<br/>+ metadata hash"]
  HASH -->|unchanged| SKIP["Skip"]
  HASH -->|new or changed| PRS["Parse<br/>hidden content dropped"]
  PRS -->|ParseError| DLQ[("Dead-letter queue<br/>SQLite")]
  PRS --> CHK["Chunk<br/>fixed, recursive, structure, parent-child"]
  CHK --> EMB["Embed (pinned model)"]
  EMB --> VS[("Qdrant local<br/>payload: ACL, is_current")]
  CHK --> ST[("SQLite state<br/>documents, chunks, parents")]
  ST --> VER["Per (series, region):<br/>newest is current"]
  VER --> VS
  ST --> TOMB["Missing from source:<br/>tombstone + delete chunks"]
  TOMB --> VS
  ST --> NDUP["SimHash near-duplicate pairs<br/>(recorded only)"]
```

Query path today: embed the question, filter in the store by the caller's principals and
`is_current`, then re-check each hit against the ACL in the state database (the source of truth).
A hit that fails the re-check is dropped and counted (`acl_dropped`), which should always be zero.

State tables: `documents` (hashes, ACL, version, currentness, status), `chunks`, `parents`, `dlq`,
`near_duplicates`, `sync_runs`.

## 7. Phase 2 as built: evaluation harness

```mermaid
flowchart LR
  FACTS["planted_facts.jsonl"] --> BG["eka eval build-golden"]
  BG --> GOLD["evals/golden_v1.jsonl<br/>166 cases, dev / test, content hash"]
  GOLD -->|dev| RET["retrieval run<br/>top 10 chunks as the asking user"]
  RET --> MET["recall@k, MRR, nDCG, distractor rate<br/>95% bootstrap CI"]
  RET --> ORA["access oracle<br/>manifest + directory, not the index"]
  ORA --> LEAK["leaks must be 0<br/>every case + deny sweep"]
  RET --> GEN["baseline generator<br/>prompt baseline-v0"]
  GEN --> CAS[("cassette<br/>hash of full request")]
  CAS --> JDG["judge (other family)<br/>faithful, relevant, correct"]
  MET --> RUN["run JSON<br/>git sha, config hash, latency, peak memory"]
  JDG --> RUN
  RUN --> CMP["compare: paired bootstrap"]
  RUN --> THR["thresholds = CI lower bound"]
  THR --> GATE["CI gate: leaks, floors"]
  RUN --> RES["RESULTS.md entry<br/>refused for stand-in embedders"]
  HUM["your 30 labels + 30 grades"] --> CALR["calibration report"]
  JDG --> CALR
```

- Retrieval, cache and leak metrics are live and deterministic; generation runs replay recorded
  calls only (ADR-006). A changed prompt, model or retrieved context changes the request hash and
  fails with "re-record required".
- The test split cannot be run without `--unlock-test`, and every use is logged.
- Phase 3 reuses this: a new retriever is one object with a `retrieve()` method, and `eka eval
  compare` shows whether it beats the dense baseline with an interval that excludes zero.

## 8. Phase 3 as built: hybrid retrieval

```mermaid
flowchart LR
  Q["question + caller principals"] --> D["dense: bge-small<br/>vector store, ACL inside"]
  Q --> K["keyword: BM25 over FTS5<br/>ACL, currency, department in the same SQL"]
  D -->|top 30| F["RRF fusion<br/>1 / (60 + rank)"]
  K -->|top 30| F
  F --> C["collapse identical chunks<br/>after access filtering"]
  C --> R["cross-encoder rerank<br/>top 20 (optional)"]
  R --> OUT["top k with per-stage timings"]
  C --> OUT
```

- Both first stages filter by access before ranking; the dense stage also re-checks the
  source-of-truth ACL, and the keyword stage re-checks the ACL it read in the same query.
- `eka eval ablate` compares `dense`, `bm25`, `hybrid`, `hybrid-nocollapse` and `hybrid-rerank` on the
  dev split. `eka query --retriever ...` runs any of them by hand.
- The keyword index is written with the chunks, so it is always as fresh as the vector index.
