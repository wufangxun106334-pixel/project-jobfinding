"""LLM/retrieval evaluation: precision@k on hand-labelled (CV, JD) pairs.

Threshold is a regression guard. Set it from a baseline run:
    pytest tests/test_eval.py -s   # prints the scores
"""
import json
from pathlib import Path

import pytest

from app.match import search
from app.metrics import mean, precision_at_k

ROOT = Path(__file__).resolve().parents[1]
LABELS = json.loads((ROOT / "data/eval/labels.json").read_text())["labels"]

# TODO(老爷): raise after you have your 30 real labels and a baseline.
THRESHOLDS = {3: 0.5}


@pytest.mark.parametrize("k", sorted(THRESHOLDS))
def test_precision_at_k(seeded_db, k):
    scores = []
    for item in LABELS:
        cv = (ROOT / "data/eval/cvs" / f"{item['cv_id']}.md").read_text()
        ranked = [m.job_id for m in search(cv, k=k)]
        p = precision_at_k(ranked, set(item["relevant"]), k)
        print(f"{item['cv_id']:<12} P@{k}={p:.2f}  {ranked}")
        scores.append(p)
    print(f"mean P@{k} = {mean(scores):.3f}")
    assert mean(scores) >= THRESHOLDS[k]
