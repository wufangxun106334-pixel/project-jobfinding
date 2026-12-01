"""Run ml/train_reranker.py as an AWS SageMaker training job.

NOT run automatically - it costs money. Prereqs:
  - `aws configure` done, a SageMaker execution role ARN, an S3 bucket
  - python -m ml.build_pairs  (creates data/eval/pairs.jsonl)

Usage:
  python -m ml.sagemaker_launch --role arn:aws:iam::<acct>:role/<SageMakerRole> \
      --bucket my-bucket [--instance ml.g4dn.xlarge] [--test-cvs cv-swe]
"""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True)
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--instance", default="ml.g4dn.xlarge")
    ap.add_argument("--test-cvs", default="")
    ap.add_argument("--mlflow-uri", default="", help="SageMaker managed MLflow tracking server ARN/URI")
    a = ap.parse_args()

    import sagemaker
    from sagemaker.huggingface import HuggingFace

    sess = sagemaker.Session(default_bucket=a.bucket)
    train_s3 = sess.upload_data(str(ROOT / "data/eval/pairs.jsonl"), key_prefix="jobfinding/pairs")

    env = {"MLFLOW_TRACKING_URI": a.mlflow_uri} if a.mlflow_uri else {}
    est = HuggingFace(
        entry_point="train_reranker.py",
        source_dir=str(ROOT / "ml"),  # ml/requirements.txt is auto-installed
        role=a.role,
        instance_type=a.instance,
        instance_count=1,
        transformers_version="4.36",
        pytorch_version="2.1",
        py_version="py310",
        hyperparameters={"epochs": 3, "test-cvs": a.test_cvs},
        environment=env,
        sagemaker_session=sess,
    )
    est.fit({"training": train_s3})
    print("model artifact:", est.model_data)


if __name__ == "__main__":
    main()
