from __future__ import annotations

import logging
import time
from typing import List, Optional

from llama_index.core.agent import FunctionAgent
from pydantic import BaseModel, Field

from .config import Settings
from .corpus import CorpusStore
from .models import build_models
from .reranker import BGEReranker
from .rewriter import QuestionRewriter
from .router import QueryRouter, Route
from .summary_store import SummaryStore
from .tools import CapabilityTools

logger = logging.getLogger(__name__)


class AskAnswer(BaseModel):
    answer: str
    sources: List[str] = Field(default_factory=list)
    elapsed_ms: int
    route: str = "agent"


class RAGService:
    """Unified-index RAG service with capability tools and query routing."""

    def __init__(self, settings: Settings):
        settings.ensure_directories()
        self.settings = settings
        self.llm, self.embed_model = build_models(settings)

        self.corpus = CorpusStore(settings, self.embed_model, self.llm)
        if not self.corpus.exists():
            raise RuntimeError(
                "Unified corpus index not found. Run: python -m src.cli ingest"
            )
        self.manifest = self.corpus.load_manifest()
        if not self.manifest:
            raise RuntimeError("Corpus manifest is empty. Run ingest first.")

        self.index = self.corpus.load_index()
        self.reranker = BGEReranker.from_settings(settings)
        self.summary_store = SummaryStore(settings, self.llm)
        self.capabilities = CapabilityTools(
            settings,
            self.index,
            self.llm,
            self.reranker,
            self.summary_store,
            self.manifest,
        )
        self.tools = self.capabilities.as_tools()
        self.router = QueryRouter(settings, self.manifest)
        self.rewriter = QuestionRewriter()

        self.agent = FunctionAgent(
            tools=self.tools,
            llm=self.llm,
            system_prompt=(
                "Answer strictly from the indexed PDF corpus. Use the capability "
                "tools when needed, avoid repeating the same call, and stop once "
                "you have enough evidence to answer."
            ),
            allow_parallel_tool_calls=settings.agent_allow_parallel_tools,
            timeout=settings.agent_timeout,
            verbose=settings.verbose_retriever,
        )

    @classmethod
    def from_env(cls) -> "RAGService":
        return cls(Settings.from_env())

    @classmethod
    def build_index(cls, settings: Settings, force: bool = False):
        settings.ensure_directories()
        llm, embed_model = build_models(settings)
        corpus = CorpusStore(settings, embed_model, llm)
        return corpus.build(force=force)

    async def ask(
        self,
        question: str,
        max_iterations: Optional[int] = None,
    ) -> AskAnswer:
        question = (question or "").strip()
        if not question:
            raise ValueError("question must not be empty")

        question = self.rewriter.rewrite(question).text

        started = time.perf_counter()
        route = self.router.route(question)

        if route == Route.DIRECT:
            answer, sources = self.capabilities.search(
                question,
                top_k=self.settings.direct_top_k,
            )
        elif route == Route.SUMMARY:
            answer, sources = self._summary_answer(question)
        elif route == Route.COMPARISON:
            answer, sources = self.capabilities.compare(question)
        else:
            answer, sources = await self._agent_answer(question, max_iterations)

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        logger.info(
            "Answer generated in %s ms via route=%s; sources=%s",
            elapsed_ms,
            route.value,
            sources,
        )
        return AskAnswer(
            answer=answer,
            sources=sources,
            elapsed_ms=elapsed_ms,
            route=route.value,
        )

    def _summary_answer(self, question: str):
        doc_ids = self.capabilities.infer_doc_ids(question)
        if len(doc_ids) == 1:
            payload = self.summary_store.load(doc_ids[0])
            if payload is None:
                return "No cached summary is available for that document.", []
            return str(payload.get("summary", "")), doc_ids
        return self.capabilities.compare(question, doc_ids=doc_ids or None)

    async def _agent_answer(self, question: str, max_iterations: Optional[int]):
        handler = self.agent.run(
            user_msg=question,
            max_iterations=max_iterations or self.settings.agent_max_iterations,
            early_stopping_method="generate",
        )
        response = await handler
        return (
            self._extract_answer(response),
            self._extract_sources(response),
        )

    @staticmethod
    def _extract_answer(response) -> str:
        message = getattr(response, "response", response)
        content = getattr(message, "content", None)
        if content:
            return str(content)
        blocks = getattr(message, "blocks", None) or []
        texts = [getattr(block, "text", "") for block in blocks]
        texts = [text for text in texts if text]
        if texts:
            return "\n".join(texts)
        return str(response)

    @staticmethod
    def _extract_sources(response) -> List[str]:
        sources: List[str] = []
        for call in getattr(response, "tool_calls", []) or []:
            name = getattr(call, "tool_name", None)
            if name is None and isinstance(call, dict):
                name = call.get("tool_name")
            if name and name not in sources:
                sources.append(str(name))
        return sources
