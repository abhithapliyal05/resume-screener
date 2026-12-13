"""Pydantic models shared by the pipeline and the API.

These are the contract between steps: the LLM's JSON output is parsed into
these models, so a malformed answer fails loudly instead of flowing on.
"""

from enum import Enum

from pydantic import BaseModel, Field, field_validator


class RequirementType(str, Enum):
    must = "must"
    nice = "nice"


class Verdict(str, Enum):
    met = "met"
    partial = "partial"
    missing = "missing"


class Requirement(BaseModel):
    id: str = Field(description="Short stable id, e.g. R1")
    text: str = Field(min_length=1)
    type: RequirementType


class ResumeLine(BaseModel):
    id: int = Field(ge=1, description="1-based line number in the redacted resume")
    text: str


class Judgement(BaseModel):
    """What the LLM returns for one requirement against one resume."""

    requirement_id: str
    verdict: Verdict
    line_ids: list[int] = Field(default_factory=list)
    quote: str = ""


class VerifiedJudgement(Judgement):
    """A judgement after code has checked the quote against the cited lines."""

    verified: bool
    flagged: bool = Field(default=False, description="True if the quote failed verification twice")


class CandidateScore(BaseModel):
    candidate_id: int
    score: float = Field(ge=0, le=100)
    judgements: list[VerifiedJudgement]


class HealthResponse(BaseModel):
    status: str
    version: str
    llm_model: str
    llm_key_configured: bool


# --- API request and response bodies -----------------------------------------


class JobCreate(BaseModel):
    description: str = Field(min_length=20, max_length=20_000)


class RequirementsUpdate(BaseModel):
    requirements: list[Requirement] = Field(min_length=1, max_length=30)

    @field_validator("requirements")
    @classmethod
    def ids_are_unique(cls, value: list[Requirement]) -> list[Requirement]:
        ids = [r.id for r in value]
        if len(ids) != len(set(ids)):
            raise ValueError("requirement ids must be unique")
        return value


class JobResponse(BaseModel):
    job_id: int
    requirements: list[Requirement]


class UploadResult(BaseModel):
    filename: str
    candidate_id: int | None = None
    score: float | None = None
    duplicate: bool = False
    error: str | None = None


class UploadResponse(BaseModel):
    results: list[UploadResult]


class RankedCandidate(BaseModel):
    rank: int = Field(description="Equal scores share a rank")
    candidate_id: int
    filename: str
    score: float
    flagged: int = Field(description="Requirements whose evidence failed verification")


class RankingResponse(BaseModel):
    job_id: int
    candidates: list[RankedCandidate]


class EvidenceItem(BaseModel):
    requirement: Requirement
    judgement: VerifiedJudgement


class EvidenceResponse(BaseModel):
    candidate_id: int
    filename: str
    score: float
    evidence: list[EvidenceItem]
    lines: list[ResumeLine] = Field(description="The redacted resume the model was shown")
