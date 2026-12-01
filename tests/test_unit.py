from pathlib import Path

from app.embeddings import FakeEmbedder
from app.ingest import chunk_job, make_splitter, parse_jd
from app.metrics import precision_at_k, recall_at_k
from app.schemas import ExplanationList

ROOT = Path(__file__).resolve().parents[1]


def test_precision_at_k():
    assert precision_at_k(["a", "b", "c"], {"a", "c"}, 2) == 0.5
    assert precision_at_k(["a", "b", "c"], {"a", "c"}, 3) == 2 / 3
    assert recall_at_k(["a", "b"], {"a", "z"}, 2) == 0.5


def test_parse_and_chunk():
    job = parse_jd(ROOT / "data/jds/ml-engineer-acme.md")
    assert job.id == "ml-engineer-acme" and job.company == "Acme Analytics"
    chunks = chunk_job(job, make_splitter())
    assert chunks and all(c.startswith("Graduate Machine Learning Engineer at Acme") for c in chunks)


def test_fake_embedder_is_deterministic_and_normalised():
    e = FakeEmbedder(256)
    a, b = e.embed_query("Python PyTorch"), e.embed_query("Python PyTorch")
    assert a == b and abs(sum(x * x for x in a) - 1) < 1e-5


def test_llm_schema_is_strict():
    schema = ExplanationList.model_json_schema()
    assert schema["additionalProperties"] is False
    assert schema["$defs"]["MatchExplanation"]["additionalProperties"] is False
