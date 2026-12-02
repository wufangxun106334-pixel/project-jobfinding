from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

JobStatus = Literal["new", "saved", "applied", "oa", "interview", "rejected", "skipped", "offer"]
ApplyVerdict = Literal["Strong Apply", "Tailor & Apply", "Stretch", "Skip"]
DEFAULT_EXCLUDED_STATUSES: tuple[JobStatus, ...] = ("applied", "rejected", "skipped", "offer")


class MatchRequest(BaseModel):
    cv_text: str = Field(min_length=20, max_length=50000)
    k: int = Field(default=5, ge=1, le=20)
    rerank: bool = True
    include_expired: bool = False
    exclude_statuses: list[JobStatus] = Field(default_factory=lambda: list(DEFAULT_EXCLUDED_STATUSES))
    location: str | None = None
    job_ids: list[str] | None = None  # score only these JDs (Go / No-Go gate)


class JobMatch(BaseModel):
    job_id: str
    title: str
    company: str | None = None
    url: str | None = None
    location: str | None = None
    deadline: date | None = None
    status: str = "new"
    score: float
    rerank_score: float | None = None
    expired: bool = False
    evidence: list[str] = Field(default_factory=list)  # top matching chunks (RAG context)
    body: str = Field(default="", exclude=True)  # full JD for reranker & LLM; excluded from JSON


class MatchResponse(BaseModel):
    matches: list[JobMatch]


class JobStatusUpdate(BaseModel):
    status: JobStatus


class JobSummary(BaseModel):
    job_id: str
    title: str
    company: str | None = None
    location: str | None = None
    deadline: date | None = None
    status: str
    url: str | None = None
    expired: bool = False


# ---- LLM structured output ----
class HardBlocker(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requirement: str = Field(description="Concrete unmet requirement from the JD")
    jd_quote: str = Field(description="Exact verbatim quote from the JD supporting this blocker")


class MatchExplanation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    fit_score: int = Field(ge=0, le=100, description="0-100, how well the CV fits this job")
    apply_verdict: ApplyVerdict
    hard_blockers: list[HardBlocker] = Field(default_factory=list)
    visa_sponsorship: Literal["yes", "no", "unknown"] = "unknown"
    visa_quote: str | None = Field(
        default=None,
        description="Verbatim JD quote about visa sponsorship, or null if unknown",
    )
    matched_skills: list[str]
    ats_keyword_gaps: list[str] = Field(
        default_factory=list,
        description="Skills/terms present in CV experience but worded differently in JD",
    )
    missing_skills: list[str]
    reason: str = Field(description="2-3 sentences, grounded only in the JD text")
    deadline: str | None = Field(default=None, description="ISO date if known, or null")
    expired: bool = False


class ExplanationList(BaseModel):
    model_config = ConfigDict(extra="forbid")

    explanations: list[MatchExplanation]


class ExplainResponse(BaseModel):
    matches: list[JobMatch]
    explanations: list[MatchExplanation]
    provider: str
