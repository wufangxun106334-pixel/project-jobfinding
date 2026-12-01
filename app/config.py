from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://postgres:postgres@localhost:5432/jobs"

    # "api" = any OpenAI-compatible /embeddings endpoint (SiliconFlow, OpenAI, Jina...)
    embedding_provider: Literal["api", "fake"] = "api"
    embedding_base_url: str | None = "https://api.siliconflow.cn/v1"  # empty = official OpenAI
    embedding_api_key: str = ""
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024
    embedding_batch_size: int = 32

    llm_provider: Literal["deepseek", "anthropic", "bedrock", "fake"] = "deepseek"
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-5-5"
    bedrock_model: str = "anthropic.claude-sonnet-5-5"
    aws_region: str = "eu-west-1"

    chunk_size: int = 1200  # characters (~300 tokens)
    chunk_overlap: int = 200
    hnsw_ef_search: int = 100

    reranker_provider: Literal["api", "local", "none"] = "api"
    reranker_base_url: str = "https://api.siliconflow.cn/v1"
    reranker_api_key: str = ""
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_timeout: float = 30.0
    reranker_path: str = "models/reranker"


@lru_cache
def get_settings() -> Settings:
    return Settings()
