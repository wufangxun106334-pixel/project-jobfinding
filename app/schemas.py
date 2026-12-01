from datetime import date

from pydantic import BaseModel, ConfigDict, Field


class MatchRequest(BaseModel):
    cv_text: str = Field(min_length=20)
    k: int = Field(default=5, ge=1, le=20)
    rerank: bool = False


class JobMatch(BaseModel):
    job_id: str
    title: str
    company: str | None = None
    url: str | None = None
    deadline: date | None = None
    score: float
    evidence: list[str] = []  # top matching chunks (RAG context)


class MatchResponse(BaseModel):
    matches: list[JobMatch]


# ---- LLM structured output (Week 2) ----
class MatchExplanation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    fit_score: int = Field(description="0-100, how well the CV fits this job")
    matched_skills: list[str]
    missing_skills: list[str]
    reason: str = Field(description="2-3 sentences, grounded only in the JD text")
    deadline: str | None = Field(description="ISO date from get_deadline, or null if unknown")
    expired: bool


class ExplanationList(BaseModel):
    model_config = ConfigDict(extra="forbid")

    explanations: list[MatchExplanation]


class ExplainResponse(BaseModel):
    matches: list[JobMatch]
    explanations: list[MatchExplanation]
    provider: str
