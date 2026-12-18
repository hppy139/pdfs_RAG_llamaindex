from __future__ import annotations

from typing import Tuple

from llama_index.core import Settings as LlamaSettings
from llama_index.embeddings.openai_like import OpenAILikeEmbedding
from llama_index.llms.openai_like import OpenAILike

from .config import Settings
from .logging_conf import configure_logging


def build_models(settings: Settings) -> Tuple[OpenAILike, OpenAILikeEmbedding]:
    """Create LLM/embedding clients and register them as LlamaIndex defaults."""
    configure_logging(settings.log_level, settings.log_file)

    llm = OpenAILike(
        model=settings.chat_model,
        api_base=settings.chat_api_base,
        api_key=settings.chat_api_key,
        context_window=settings.chat_context_window,
        is_chat_model=True,
        is_function_calling_model=True,
        max_retries=settings.chat_max_retries,
        timeout=settings.chat_timeout,
        reuse_client=settings.chat_reuse_client,
    )

    embed_model = OpenAILikeEmbedding(
        model_name=settings.embed_model,
        api_base=settings.embed_api_base,
        api_key=settings.embed_api_key,
        embed_batch_size=settings.embed_batch_size,
    )

    LlamaSettings.llm = llm
    LlamaSettings.embed_model = embed_model
    return llm, embed_model
