import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)


class ProjectCreate(StrictModel):
    title: str = Field(min_length=1, max_length=160)
    question: str = Field(min_length=1, max_length=6000)
    scope: str = Field(default="", max_length=6000)


class ProjectPatch(StrictModel):
    title: str | None = Field(default=None, min_length=1, max_length=160)
    question: str | None = Field(default=None, min_length=1, max_length=6000)
    scope: str | None = Field(default=None, max_length=6000)
    archived: bool | None = None


class DocumentCreate(StrictModel):
    title: str = Field(min_length=1, max_length=400)
    content: str = Field(min_length=1, max_length=1_000_000)
    url: str = Field(default="", max_length=2000)
    authors: list[str] = Field(default_factory=list, max_length=100)
    year: int | None = Field(default=None, ge=1500, le=2200)
    kind: Literal["text", "pdf", "docx", "web", "abstract"] = "text"

    @field_validator("url")
    @classmethod
    def safe_url(cls, value):
        if value and not value.startswith(("http://", "https://")):
            raise ValueError("来源链接必须使用 http 或 https")
        return value


class URLInput(StrictModel):
    url: str = Field(min_length=1, max_length=2000)


class QueryInput(StrictModel):
    query: str = Field(min_length=1, max_length=3000)
    limit: int = Field(default=8, ge=1, le=20)


class RetrievalDiagnosticInput(QueryInput):
    mode: Literal["bm25", "vector", "rrf"] = "bm25"
    document_ids: (
        list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]] | None
    ) = Field(default=None, max_length=100)
    year_from: int | None = Field(default=None, ge=1500, le=2200)
    year_to: int | None = Field(default=None, ge=1500, le=2200)


class MultimodalSearchInput(StrictModel):
    query: str = Field(default="", max_length=3000)
    image_base64: str | None = Field(default=None, max_length=5_592_408)
    mode: Literal["lexical", "visual", "hybrid", "colsmol"] = "hybrid"
    limit: int = Field(default=8, ge=1, le=20)
    document_ids: list[Annotated[str, StringConstraints(min_length=1, max_length=100)]] | None = Field(
        default=None, max_length=100
    )


class UnifiedSearchInput(StrictModel):
    query: str = Field(default="", max_length=3000)
    image_base64: str | None = Field(default=None, max_length=5_592_408)
    limit: int = Field(default=8, ge=1, le=20)


class AnswerFromRetrievalInput(StrictModel):
    snapshot_id: str = Field(pattern=r"^[0-9a-f]{32}$")


ClaimStatus = Literal["supported", "partial", "contradicted", "insufficient", "unreviewed"]


class ClaimReview(StrictModel):
    status: ClaimStatus
    reason: str = Field(min_length=1, max_length=6000)
    expected_review_token: str = Field(pattern=r"^[0-9a-f]{64}$")


class MemoryCreate(StrictModel):
    kind: Literal["context", "decision", "finding", "question"]
    content: str = Field(min_length=1, max_length=12000)
    source_ids: list[str] = Field(default_factory=list, max_length=30)
    supersedes_id: str | None = None


class MemoryPatch(StrictModel):
    content: str | None = Field(default=None, min_length=1, max_length=12000)
    status: Literal["active", "proposed", "superseded"] | None = None


class RunCreate(StrictModel):
    question: str = Field(min_length=1, max_length=6000)
    mode: Literal["research", "update", "experiment"] = "research"
    max_sources: int = Field(default=8, ge=1, le=20)
    max_model_calls: int = Field(default=10, ge=4, le=40)
    allow_web: bool = False
    followup_strategy: Literal["gap_driven", "query_driven", "never"] = "gap_driven"
    max_followups: int = Field(default=1, ge=0, le=3)


class ReportPatch(StrictModel):
    body: str = Field(min_length=1, max_length=200000)
    title: str | None = Field(default=None, min_length=1, max_length=400)


class ChatInput(StrictModel):
    message: str = Field(min_length=1, max_length=6000)


class ExperimentCreate(StrictModel):
    title: str = Field(min_length=1, max_length=300)
    hypothesis: str = Field(default="", max_length=12000)
    config: dict = Field(default_factory=dict)
    metrics: dict = Field(default_factory=dict)
    notes: str = Field(default="", max_length=24000)

    @field_validator("config", "metrics")
    @classmethod
    def finite_json(cls, value):
        json.dumps(value, allow_nan=False)
        return value


# Only these constrained structures can cross the model/program boundary.
class ModelConnectionOutput(StrictModel):
    status: Literal["ok"]


class PlanOutput(StrictModel):
    questions: list[ShortText] = Field(min_length=1, max_length=8)
    queries: list[ShortText] = Field(default_factory=list, max_length=4)


class EvidenceOutput(StrictModel):
    chunk_id: str
    quote: str = Field(min_length=8, max_length=1600)


class FindingOutput(StrictModel):
    text: str = Field(min_length=1, max_length=2000)
    evidence: list[EvidenceOutput] = Field(default_factory=list, max_length=6)


class MemoryConflictOutput(StrictModel):
    memory_id: str = Field(min_length=1, max_length=100)
    claim_index: int = Field(ge=0, le=11)
    reason: str = Field(min_length=1, max_length=2000)


class AnalysisOutput(StrictModel):
    claims: list[FindingOutput] = Field(default_factory=list, max_length=12)
    gaps: list[ShortText] = Field(default_factory=list, max_length=6)
    follow_up_query: str = Field(default="", max_length=500)
    memory_conflicts: list[MemoryConflictOutput] = Field(default_factory=list, max_length=12)


class VerdictOutput(StrictModel):
    claim_index: int = Field(ge=0)
    status: ClaimStatus
    reason: str = Field(min_length=1, max_length=4000)


class ReviewOutput(StrictModel):
    verdicts: list[VerdictOutput] = Field(default_factory=list, max_length=12)


class SectionOutput(StrictModel):
    heading: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=16000)
    claim_indices: list[int] = Field(default_factory=list, max_length=12)


class ReportOutput(StrictModel):
    title: str = Field(min_length=1, max_length=300)
    sections: list[SectionOutput] = Field(min_length=1, max_length=12)
    limitations: list[ShortText] = Field(default_factory=list, max_length=12)
    next_steps: list[ShortText] = Field(default_factory=list, max_length=10)


class AnswerOutput(StrictModel):
    answer: str = Field(min_length=1, max_length=12000)
    evidence: list[EvidenceOutput] = Field(default_factory=list, max_length=12)


class AnswerReviewOutput(StrictModel):
    status: Literal["supported", "partial", "contradicted", "insufficient"]
    reason: str = Field(min_length=1, max_length=4000)


class VisualAnswerReference(StrictModel):
    source_id: str = Field(pattern=r"^[PT][1-9][0-9]*$")
    quote: str = Field(default="", max_length=1600)


class VisualAnswerClaim(StrictModel):
    text: str = Field(min_length=1, max_length=3000)
    references: list[VisualAnswerReference] = Field(min_length=1, max_length=6)


class VisualAnswerOutput(StrictModel):
    status: Literal["answerable", "insufficient"]
    claims: list[VisualAnswerClaim] = Field(default_factory=list, max_length=10)


class VisualClaimVerdict(StrictModel):
    claim_index: int = Field(ge=0, le=9)
    status: Literal["supported", "partial", "contradicted", "insufficient"]
    reason: str = Field(min_length=1, max_length=2000)


class VisualAnswerReviewOutput(StrictModel):
    verdicts: list[VisualClaimVerdict] = Field(min_length=1, max_length=10)


ComparisonField = Literal[
    "research_question", "method", "datasets", "experimental_setup", "metrics", "limitations"
]
ComparisonDocumentId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class ComparisonInput(StrictModel):
    document_ids: list[ComparisonDocumentId] = Field(min_length=2, max_length=5)
    question: str = Field(default="", max_length=2000)
    fields: list[ComparisonField] = Field(
        default_factory=lambda: ["method", "datasets", "experimental_setup", "metrics", "limitations"],
        min_length=1,
        max_length=6,
    )

    @field_validator("document_ids", "fields")
    @classmethod
    def unique_items(cls, values):
        if len(set(values)) != len(values):
            raise ValueError("比较文档和字段不能重复")
        return values


class ComparisonCellOutput(StrictModel):
    document_id: ComparisonDocumentId
    field: ComparisonField
    value: str = Field(default="", max_length=2000)
    status: Literal["reported", "not_found", "insufficient"]
    conditions: str = Field(default="", max_length=1500)
    reason: str = Field(default="", max_length=1000)
    evidence: list[EvidenceOutput] = Field(default_factory=list, max_length=4)


class ComparisonDifferenceOutput(StrictModel):
    field: ComparisonField
    summary: str = Field(min_length=1, max_length=2000)
    conditions: str = Field(min_length=1, max_length=1500)
    evidence: list[EvidenceOutput] = Field(default_factory=list, max_length=8)


class ComparisonOutput(StrictModel):
    cells: list[ComparisonCellOutput] = Field(min_length=1, max_length=30)
    differences: list[ComparisonDifferenceOutput] = Field(default_factory=list, max_length=6)


class ScheduleInput(StrictModel):
    enabled: bool = False
    interval_hours: int = Field(default=168, ge=6, le=720)
    question: str = Field(min_length=1, max_length=6000)
    allow_web: bool = True
    max_model_calls: int = Field(default=8, ge=4, le=20)
