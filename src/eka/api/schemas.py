from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_QUESTION_CHARS = 1000


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    top_k: int = Field(default=5, ge=1, le=10)

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value


class ChunkOut(BaseModel):
    n: int
    chunk_id: str
    doc_id: str
    uri: str
    title: str
    locator: str
    version: str | None
    is_current: bool
    score: float
    text: str


class RetrievalOut(BaseModel):
    retriever: str
    chunks: list[ChunkOut]
    duplicates_collapsed: int


class CitationOut(BaseModel):
    n: int
    doc_id: str
    uri: str
    title: str
    locator: str
    version: str | None
    is_current: bool


class UsageOut(BaseModel):
    input_tokens: int
    output_tokens: int
    #: Streamed answers only: wall time from the request arriving to the first token.
    time_to_first_token_ms: float | None = None


class VersionsOut(BaseModel):
    prompt: str
    prompt_sha: str
    model: str
    retriever: str
    embedder: str


class QueryResponse(BaseModel):
    request_id: str
    retrieval: RetrievalOut
    #: Set when generation is on. ``answer`` is empty and ``refused`` true on a refusal.
    answer: str | None = None
    refused: bool | None = None
    refusal_reason: str | None = None
    citations: list[CitationOut] = []
    usage: UsageOut | None = None
    versions: VersionsOut | None = None
    #: None when no cache is configured, else "miss", "exact" or "semantic".
    cache: str | None = None


class WhoAmI(BaseModel):
    subject: str
    name: str | None
    groups: list[str]
    principals: list[str]
    issuer: str
    expires_at: int
