"""Fine-tune a cross-encoder reranker on labelled (CV, JD) pairs; track with MLflow.

Local:      python -m ml.train_reranker --pairs data/eval/pairs.jsonl --test-cvs cv-swe
SageMaker:  launched by ml/sagemaker_launch.py (reads SM_CHANNEL_TRAINING / SM_MODEL_DIR)

Logs to MLflow: params, baseline vs fine-tuned precision@k on held-out CVs, model artifact.
"""
import argparse
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `app` imports work on SageMaker too

import mlflow
from sentence_transformers import CrossEncoder, InputExample
from torch.utils.data import DataLoader

try:
    from app.metrics import mean, precision_at_k
except ImportError:  # on SageMaker only ml/ is uploaded
    def precision_at_k(ranked, relevant, k):
        return sum(1 for j in ranked[:k] if j in relevant) / k if ranked[:k] else 0.0

    def mean(xs):
        return sum(xs) / len(xs) if xs else 0.0


def load_pairs(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def evaluate(model: CrossEncoder, pairs: list[dict], ks=(1, 3)) -> dict[str, float]:
    by_cv: dict[str, list[dict]] = defaultdict(list)
    for p in pairs:
        by_cv[p["cv_id"]].append(p)
    out = {}
    for k in ks:
        scores = []
        for rows in by_cv.values():
            preds = model.predict([(r["cv"], r["jd"]) for r in rows])
            ranked = [r["job_id"] for _, r in sorted(zip(preds, rows), key=lambda x: -x[0])]
            relevant = {r["job_id"] for r in rows if r["label"] > 0.5}
            scores.append(precision_at_k(ranked, relevant, k))
        out[f"precision_at_{k}"] = mean(scores)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path,
                    default=Path(os.environ.get("SM_CHANNEL_TRAINING", "data/eval")) / "pairs.jsonl")
    ap.add_argument("--base-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--test-cvs", default="", help="comma-separated cv_ids held out for evaluation")
    ap.add_argument("--out", default=os.environ.get("SM_MODEL_DIR", "models/reranker"))
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    random.seed(a.seed)

    pairs = load_pairs(a.pairs)
    test_ids = {c for c in a.test_cvs.split(",") if c}
    train = [p for p in pairs if p["cv_id"] not in test_ids]
    test = [p for p in pairs if p["cv_id"] in test_ids] or train
    if not test_ids:
        print("WARNING: no --test-cvs given; evaluating on training data (scores are optimistic)")

    mlflow.set_experiment("jobfinding-reranker")
    with mlflow.start_run():
        mlflow.log_params({"base_model": a.base_model, "epochs": a.epochs, "batch_size": a.batch_size,
                           "lr": a.lr, "n_train": len(train), "n_test": len(test),
                           "test_cvs": ",".join(sorted(test_ids)) or "train"})

        model = CrossEncoder(a.base_model, num_labels=1)
        mlflow.log_metrics({f"baseline_{k}": v for k, v in evaluate(model, test).items()})

        examples = [InputExample(texts=[p["cv"], p["jd"]], label=float(p["label"])) for p in train]
        loader = DataLoader(examples, shuffle=True, batch_size=a.batch_size)
        model.fit(train_dataloader=loader, epochs=a.epochs, optimizer_params={"lr": a.lr},
                  warmup_steps=max(1, len(loader) // 10), show_progress_bar=True)

        metrics = evaluate(model, test)
        mlflow.log_metrics({f"finetuned_{k}": v for k, v in metrics.items()})
        print(json.dumps(metrics, indent=2))

        model.save(a.out)
        mlflow.log_artifacts(a.out, artifact_path="reranker")
        print(f"saved -> {a.out}")


if __name__ == "__main__":
    main()
