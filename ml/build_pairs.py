"""labels.json + CVs + JDs -> (cv, jd, label) pairs for reranker fine-tuning.

Usage: python -m ml.build_pairs --out data/eval/pairs.jsonl
"""
import argparse
import json
from pathlib import Path

from app.ingest import load_dir

ROOT = Path(__file__).resolve().parents[1]


def build(labels_path: Path, cv_dir: Path, jd_dir: Path) -> list[dict]:
    labels = json.loads(labels_path.read_text())["labels"]
    jobs = load_dir(jd_dir)
    pairs = []
    for item in labels:
        cv = (cv_dir / f"{item['cv_id']}.md").read_text()
        relevant = set(item["relevant"])
        for j in jobs:
            pairs.append({"cv_id": item["cv_id"], "job_id": j.id, "cv": cv,
                          "jd": f"{j.title} at {j.company}\n{j.body}",
                          "label": 1.0 if j.id in relevant else 0.0})
    return pairs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=ROOT / "data/eval/labels.json", type=Path)
    ap.add_argument("--cvs", default=ROOT / "data/eval/cvs", type=Path)
    ap.add_argument("--jds", default=ROOT / "data/jds", type=Path)
    ap.add_argument("--out", default=ROOT / "data/eval/pairs.jsonl", type=Path)
    a = ap.parse_args()
    rows = build(a.labels, a.cvs, a.jds)
    a.out.write_text("\n".join(json.dumps(r) for r in rows))
    print(f"wrote {len(rows)} pairs ({sum(r['label'] for r in rows):.0f} positive) -> {a.out}")
