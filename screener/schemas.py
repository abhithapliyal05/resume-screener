"""Pydantic models shared by the pipeline and the API.

These are the contract between steps: the LLM's JSON output is parsed into
these models, so a malformed answer fails loudly instead of flowing on.
"""

from enum import Enum

from pydantic import BaseModel, Field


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
