from fastapi import FastAPI, HTTPException

from app import llm
from app.config import get_settings
from app.match import search
from app.schemas import ExplainResponse, MatchRequest, MatchResponse

app = FastAPI(title="JobFinding RAG Matcher", version="0.1.0")


@app.get("/health")
def health() -> dict:
    s = get_settings()
    return {"status": "ok", "embedding": s.embedding_provider, "llm": s.llm_provider}


@app.post("/match", response_model=MatchResponse)
def match(req: MatchRequest) -> MatchResponse:
    return MatchResponse(matches=search(req.cv_text, req.k, rerank=req.rerank))


@app.post("/match/explain", response_model=ExplainResponse)
def match_explain(req: MatchRequest) -> ExplainResponse:
    matches = search(req.cv_text, req.k, rerank=req.rerank)
    try:
        explanations = llm.explain(req.cv_text, matches)
    except llm.LLMRefusal as e:
        raise HTTPException(status_code=422, detail=f"model refused: {e}")
    return ExplainResponse(matches=matches, explanations=explanations,
                           provider=get_settings().llm_provider)
