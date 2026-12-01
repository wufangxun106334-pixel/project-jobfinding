"""Optional second-stage reranker: fine-tuned cross-encoder from ml/train_reranker.py.
Requires requirements-ml.txt. Falls back to vector order if the model is missing."""
import logging
from functools import lru_cache
from pathlib import Path

from app.config import get_settings
from app.schemas import JobMatch

log = logging.getLogger(__name__)


@lru_cache
def _load():
    path = Path(get_settings().reranker_path)
    if not path.exists():
        log.warning("Reranker not found at %s; skipping rerank", path)
        return None
    from sentence_transformers import CrossEncoder

    return CrossEncoder(str(path))


def rerank(cv_text: str, matches: list[JobMatch]) -> list[JobMatch]:
    model = _load()
    if model is None or not matches:
        return matches
    pairs = [(cv_text, " ".join(m.evidence)) for m in matches]
    scores = model.predict(pairs)
    for m, s in zip(matches, scores):
        m.score = float(s)
    return sorted(matches, key=lambda m: m.score, reverse=True)
