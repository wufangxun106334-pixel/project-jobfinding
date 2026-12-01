"""Second-stage reranker: SiliconFlow /v1/rerank API or optional local CrossEncoder.

Never mutates Stage-1 cosine `score`; populates `rerank_score` instead and falls back
gracefully to Stage-1 ordering on missing credentials, missing model, or API failure.
"""
import logging
from pathlib import Path

import httpx

from app.config import get_settings
from app.schemas import JobMatch

log = logging.getLogger(__name__)

_LOCAL_MODEL = None
_LOCAL_MODEL_PATH: str | None = None


def _doc_text(m: JobMatch) -> str:
    content = m.body.strip() if m.body else " ".join(m.evidence)
    return f"{m.title} at {m.company or 'unknown'}\n{content}"


def _sort_reranked(matches: list[JobMatch]) -> list[JobMatch]:
    return sorted(
        matches,
        key=lambda m: (m.rerank_score is not None, m.rerank_score if m.rerank_score is not None else m.score),
        reverse=True,
    )


def _load_local():
    global _LOCAL_MODEL, _LOCAL_MODEL_PATH
    path_str = get_settings().reranker_path
    if _LOCAL_MODEL is not None and _LOCAL_MODEL_PATH == path_str:
        return _LOCAL_MODEL
    path = Path(path_str)
    if not path.exists():
        log.warning("Local reranker not found at %s; skipping rerank", path)
        return None
    try:
        from sentence_transformers import CrossEncoder
    except ImportError:
        log.warning("sentence_transformers not installed; skipping local rerank")
        return None
    _LOCAL_MODEL = CrossEncoder(str(path))
    _LOCAL_MODEL_PATH = path_str
    return _LOCAL_MODEL


def _rerank_api(cv_text: str, matches: list[JobMatch]) -> list[JobMatch]:
    s = get_settings()
    api_key = s.reranker_api_key or s.embedding_api_key
    if not api_key:
        log.warning("Reranker API key missing; skipping API rerank")
        return matches

    url = f"{s.reranker_base_url.rstrip('/')}/rerank"
    payload = {
        "model": s.reranker_model,
        "query": cv_text,
        "documents": [_doc_text(m) for m in matches],
        "return_documents": False,
    }
    try:
        resp = httpx.post(
            url,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=s.reranker_timeout,
        )
        resp.raise_for_status()
        results = resp.json()["results"]
        for item in results:
            idx = int(item["index"])
            if 0 <= idx < len(matches):
                matches[idx].rerank_score = float(item["relevance_score"])
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        log.warning("API rerank failed (%s); falling back to Stage-1 order", exc)
        return matches
    return _sort_reranked(matches)


def _rerank_local(cv_text: str, matches: list[JobMatch]) -> list[JobMatch]:
    model = _load_local()
    if model is None:
        return matches
    pairs = [(cv_text, _doc_text(m)) for m in matches]
    scores = model.predict(pairs)
    for m, score in zip(matches, scores):
        m.rerank_score = float(score)
    return _sort_reranked(matches)


def rerank(cv_text: str, matches: list[JobMatch]) -> list[JobMatch]:
    if not matches:
        return matches
    provider = get_settings().reranker_provider
    if provider == "none":
        return matches
    if provider == "local":
        return _rerank_local(cv_text, matches)
    return _rerank_api(cv_text, matches)
