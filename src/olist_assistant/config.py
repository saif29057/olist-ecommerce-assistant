"""Centralised configuration, read from environment variables / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env")


def _path(env: str, default: str) -> Path:
    p = Path(os.getenv(env, default))
    return p if p.is_absolute() else ROOT_DIR / p


@dataclass(frozen=True)
class Settings:
    llm_provider: str = os.getenv("LLM_PROVIDER", "groq")
    llm_model: str = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
    llm_fast_model: str = os.getenv("LLM_FAST_MODEL", "openai/gpt-oss-20b")
    db_path: Path = _path("OLIST_DB_PATH", "data/olist.db")
    raw_data_dir: Path = _path("OLIST_RAW_DIR", "data/raw")
    policies_dir: Path = _path("POLICIES_DIR", "policies")
    retriever: str = os.getenv("RETRIEVER", "rerank_bm25")
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    reranker_model: str = os.getenv("RERANKER_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
    router: str = os.getenv("ROUTER", "llm")
    tool_backend: str = os.getenv("TOOL_BACKEND", "direct")
    sql_few_shot: int = int(os.getenv("SQL_FEW_SHOT", "3"))  # 0 disables dynamic few-shot examples
    sql_row_limit: int = int(os.getenv("SQL_ROW_LIMIT", "200"))
    sql_timeout_s: float = float(os.getenv("SQL_TIMEOUT_S", "10"))
    llm_cache_path: Path = _path("LLM_CACHE_PATH", "data/llm_cache.sqlite")


settings = Settings()


_CACHE_READY = False


def enable_llm_cache() -> bool:
    """Persist LLM answers in SQLite (exact prompt match).

    Saves the free-tier quota and makes the demo instant for questions already asked.
    Disabled with ``LLM_CACHE=0`` (the benchmarks disable it to measure real latency).
    """
    global _CACHE_READY
    if os.getenv("LLM_CACHE", "1") == "0":
        return False
    if not _CACHE_READY:
        import warnings

        from langchain_community.cache import SQLiteCache

        warnings.filterwarnings("ignore", message=".*allowed_objects.*")
        from langchain_core.globals import set_llm_cache

        settings.llm_cache_path.parent.mkdir(parents=True, exist_ok=True)
        set_llm_cache(SQLiteCache(database_path=str(settings.llm_cache_path)))
        _CACHE_READY = True
    return True


def get_llm(fast: bool = False, temperature: float = 0.0):
    """Return a LangChain chat model for the configured provider.

    Uses ``init_chat_model`` so switching provider is only a matter of env vars
    (LLM_PROVIDER / LLM_MODEL + the provider's API key).
    """
    from langchain.chat_models import init_chat_model

    enable_llm_cache()
    model = settings.llm_fast_model if fast else settings.llm_model
    return init_chat_model(model, model_provider=settings.llm_provider, temperature=temperature)
