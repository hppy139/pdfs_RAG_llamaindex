from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


def load_env_file(path: str = ".env") -> None:
    """Minimal .env loader that does not override already-set environment variables."""
    env_path = Path(path)
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def _get(name: str, default: str) -> str:
    return os.getenv(name, default)


def _get_int(name: str, default: int) -> int:
    return int(_get(name, str(default)))


def _get_float(name: str, default: float) -> float:
    return float(_get(name, str(default)))


def _get_bool(name: str, default: bool) -> bool:
    raw = _get(name, "true" if default else "false").strip().lower()
    return raw in {"1", "true", "yes", "on"}


class Settings(BaseModel):
    """Runtime configuration for the unified multi-PDF RAG system."""

    data_dir: Path = Field(default=Path("data/pdfs"))
    storage_dir: Path = Field(default=Path("storage"))
    log_level: str = "INFO"
    log_file: Optional[Path] = None

    embed_model: str = "BAAI/bge-m3"
    embed_api_base: str = "https://api.siliconflow.cn/v1"
    embed_api_key: str = ""
    embed_batch_size: int = 10

    chat_model: str = "qwen3.5-flash"
    chat_api_base: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    chat_api_key: str = ""
    chat_context_window: int = 128000
    chat_timeout: float = 20.0
    chat_max_retries: int = 1
    chat_reuse_client: bool = False

    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_endpoint: str = "https://api.siliconflow.cn/v1/rerank"
    rerank_api_key: str = ""
    rerank_top_n: int = 3
    rerank_timeout: int = 15

    chunk_size: int = 1024
    vector_top_k: int = 10
    bm25_top_k: int = 10
    fusion_top_k: int = 10
    retriever_weights: List[float] = Field(default_factory=lambda: [0.7, 0.3])
    verbose_retriever: bool = False

    agent_max_iterations: int = 5
    agent_timeout: int = 180
    agent_allow_parallel_tools: bool = False

    corpus_dir: Path = Field(default=Path("storage/corpus"))
    summaries_dir: Path = Field(default=Path("storage/summaries"))
    corpus_manifest: Path = Field(default=Path("storage/corpus_manifest.json"))
    summary_max_chunks: int = 12
    direct_top_k: int = 8
    compare_top_k_per_doc: int = 5
    enable_router: bool = True

    @field_validator(
        "data_dir",
        "storage_dir",
        "log_file",
        "corpus_dir",
        "summaries_dir",
        "corpus_manifest",
        mode="before",
    )
    @classmethod
    def _coerce_path(cls, value):
        if value is None or isinstance(value, Path):
            return value
        return Path(str(value)).expanduser()

    @field_validator("retriever_weights")
    @classmethod
    def _validate_weights(cls, value: List[float]) -> List[float]:
        if len(value) != 2:
            raise ValueError("retriever_weights must contain exactly two numbers")
        if any(weight < 0 for weight in value):
            raise ValueError("retriever_weights must be non-negative")
        total = sum(value)
        if total <= 0:
            raise ValueError("retriever_weights must have a positive sum")
        return [weight / total for weight in value]

    @classmethod
    def from_env(cls) -> "Settings":
        load_env_file(os.getenv("RAG_ENV_FILE", ".env"))
        weights = [
            float(part.strip())
            for part in _get("RAG_RETRIEVER_WEIGHTS", "0.7,0.3").split(",")
            if part.strip()
        ]
        return cls(
            data_dir=_get("RAG_DATA_DIR", "data/pdfs"),
            storage_dir=_get("RAG_STORAGE_DIR", "storage"),
            log_level=_get("RAG_LOG_LEVEL", "INFO"),
            log_file=os.getenv("RAG_LOG_FILE"),
            embed_model=_get("RAG_EMBED_MODEL", "BAAI/bge-m3"),
            embed_api_base=_get("RAG_EMBED_API_BASE", "https://api.siliconflow.cn/v1"),
            embed_api_key=_get("RAG_EMBED_API_KEY", ""),
            embed_batch_size=_get_int("RAG_EMBED_BATCH_SIZE", 10),
            chat_model=_get("RAG_CHAT_MODEL", "qwen3.5-flash"),
            chat_api_base=_get(
                "RAG_CHAT_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1"
            ),
            chat_api_key=_get("RAG_CHAT_API_KEY", ""),
            chat_context_window=_get_int("RAG_CHAT_CONTEXT_WINDOW", 128000),
            chat_timeout=_get_float("RAG_CHAT_TIMEOUT", 20.0),
            chat_max_retries=_get_int("RAG_CHAT_MAX_RETRIES", 1),
            chat_reuse_client=_get_bool("RAG_CHAT_REUSE_CLIENT", False),
            rerank_model=_get("RAG_RERANK_MODEL", "BAAI/bge-reranker-v2-m3"),
            rerank_endpoint=_get("RAG_RERANK_ENDPOINT", "https://api.siliconflow.cn/v1/rerank"),
            rerank_api_key=_get("RAG_RERANK_API_KEY", ""),
            rerank_top_n=_get_int("RAG_RERANK_TOP_N", 3),
            rerank_timeout=_get_int("RAG_RERANK_TIMEOUT", 15),
            chunk_size=_get_int("RAG_CHUNK_SIZE", 1024),
            vector_top_k=_get_int("RAG_VECTOR_TOP_K", 10),
            bm25_top_k=_get_int("RAG_BM25_TOP_K", 10),
            fusion_top_k=_get_int("RAG_FUSION_TOP_K", 10),
            retriever_weights=weights,
            verbose_retriever=_get_bool("RAG_VERBOSE_RETRIEVER", False),
            agent_max_iterations=_get_int("RAG_AGENT_MAX_ITERATIONS", 5),
            agent_timeout=_get_int("RAG_AGENT_TIMEOUT", 180),
            agent_allow_parallel_tools=_get_bool("RAG_AGENT_ALLOW_PARALLEL_TOOLS", False),
            corpus_dir=_get("RAG_CORPUS_DIR", "storage/corpus"),
            summaries_dir=_get("RAG_SUMMARIES_DIR", "storage/summaries"),
            corpus_manifest=_get("RAG_CORPUS_MANIFEST", "storage/corpus_manifest.json"),
            summary_max_chunks=_get_int("RAG_SUMMARY_MAX_CHUNKS", 12),
            direct_top_k=_get_int("RAG_DIRECT_TOP_K", 8),
            compare_top_k_per_doc=_get_int("RAG_COMPARE_TOP_K_PER_DOC", 5),
            enable_router=_get_bool("RAG_ENABLE_ROUTER", True),
        )

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.corpus_dir.mkdir(parents=True, exist_ok=True)
        self.summaries_dir.mkdir(parents=True, exist_ok=True)
        self.corpus_manifest.parent.mkdir(parents=True, exist_ok=True)
        if self.log_file is not None:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
