from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from llama_index.core import get_response_synthesizer
from llama_index.core.retrievers import QueryFusionRetriever, VectorIndexRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.core.tools import FunctionTool
from llama_index.retrievers.bm25 import BM25Retriever

from .config import Settings
from .corpus import CorpusDocument
from .reranker import BGEReranker
from .summary_store import SummaryStore

logger = logging.getLogger(__name__)


class CapabilityTools:
    """Small set of production tools, independent of the PDF count."""

    def __init__(
        self,
        settings: Settings,
        index,
        llm,
        reranker: BGEReranker,
        summary_store: SummaryStore,
        manifest: Dict[str, CorpusDocument],
    ):
        self.settings = settings
        self.index = index
        self.llm = llm
        self.reranker = reranker
        self.summary_store = summary_store
        self.manifest = manifest

    def infer_doc_ids(
        self,
        question: str,
        doc_ids: Optional[List[str]] = None,
    ) -> List[str]:
        if doc_ids:
            return [doc_id for doc_id in doc_ids if doc_id in self.manifest]
        question_lower = question.lower()
        found = []
        for doc in self.manifest.values():
            candidates = {
                doc.doc_id.lower(),
                doc.filename.lower(),
                Path(doc.filename).stem.lower(),
            }
            if any(candidate in question_lower for candidate in candidates):
                found.append(doc.doc_id)
        return found or list(self.manifest.keys())

    def _retrieve(
        self,
        query: str,
        doc_ids: Optional[List[str]] = None,
        top_k: Optional[int] = None,
    ) -> List[NodeWithScore]:
        limit = top_k or self.settings.direct_top_k
        vector_retriever = VectorIndexRetriever(
            index=self.index,
            similarity_top_k=max(limit, self.settings.vector_top_k),
        )
        bm25_retriever = BM25Retriever.from_defaults(
            docstore=self.index.docstore,
            similarity_top_k=max(limit, self.settings.bm25_top_k),
        )
        fusion = QueryFusionRetriever(
            llm=self.llm,
            retrievers=[vector_retriever, bm25_retriever],
            retriever_weights=self.settings.retriever_weights,
            similarity_top_k=max(limit, self.settings.fusion_top_k),
            num_queries=1,
            mode="relative_score",
            use_async=False,
            verbose=self.settings.verbose_retriever,
        )

        nodes = fusion.retrieve(query)
        if doc_ids:
            nodes = [
                node
                for node in nodes
                if node.node.metadata.get("doc_id") in set(doc_ids)
            ]
        nodes = nodes[:limit]
        return self.reranker.postprocess_nodes(nodes, QueryBundle(query))

    def _synthesize(self, query: str, nodes: List[NodeWithScore]) -> str:
        if not nodes:
            return "No relevant evidence was found in the indexed documents."
        synthesizer = get_response_synthesizer(
            llm=self.llm,
            verbose=self.settings.verbose_retriever,
        )
        return str(synthesizer.synthesize(query, nodes=nodes))

    @staticmethod
    def _sources(nodes: List[NodeWithScore]) -> List[str]:
        sources = []
        for node in nodes:
            doc_id = node.node.metadata.get("doc_id")
            if doc_id and doc_id not in sources:
                sources.append(str(doc_id))
        return sources

    def search(
        self,
        query: str,
        doc_ids: Optional[List[str]] = None,
        top_k: Optional[int] = None,
    ) -> Tuple[str, List[str]]:
        nodes = self._retrieve(query, doc_ids=doc_ids, top_k=top_k)
        return self._synthesize(query, nodes), self._sources(nodes)

    def hybrid_search(
        self,
        query: str,
        doc_ids: Optional[List[str]] = None,
        top_k: Optional[int] = None,
    ) -> str:
        answer, sources = self.search(query, doc_ids=doc_ids, top_k=top_k)
        if sources:
            return f"{answer}\n\nSources: {', '.join(sources)}"
        return answer

    def get_document_summary(self, doc_id: str) -> str:
        payload = self.summary_store.load(doc_id)
        if payload is None:
            return f"No cached summary found for doc_id='{doc_id}'."
        return str(payload.get("summary", ""))

    def compare(
        self,
        question: str,
        doc_ids: Optional[List[str]] = None,
    ) -> Tuple[str, List[str]]:
        resolved_ids = self.infer_doc_ids(question, doc_ids)
        per_doc = self.settings.compare_top_k_per_doc
        merged: List[NodeWithScore] = []
        for doc_id in resolved_ids:
            merged.extend(
                self._retrieve(
                    question,
                    doc_ids=[doc_id],
                    top_k=per_doc,
                )
            )
        reranked = self.reranker.postprocess_nodes(
            merged,
            QueryBundle(question),
        )
        return self._synthesize(question, reranked), self._sources(reranked)

    def compare_documents(
        self,
        question: str,
        doc_ids: Optional[List[str]] = None,
    ) -> str:
        answer, sources = self.compare(question, doc_ids=doc_ids)
        if sources:
            return f"{answer}\n\nSources: {', '.join(sources)}"
        return answer

    def list_documents(self) -> str:
        payload = [
            {
                "doc_id": doc.doc_id,
                "filename": doc.filename,
                "node_count": doc.node_count,
                "updated_at": doc.updated_at,
            }
            for doc in self.manifest.values()
        ]
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def metadata_lookup(self, doc_id: str) -> str:
        doc = self.manifest.get(doc_id)
        if doc is None:
            return f"Unknown doc_id='{doc_id}'."
        return json.dumps(doc.model_dump(), ensure_ascii=False, indent=2)

    def as_tools(self) -> List[FunctionTool]:
        return [
            FunctionTool.from_defaults(
                fn=self.hybrid_search,
                name="hybrid_search",
                description=(
                    "Search across all indexed PDFs using hybrid retrieval and rerank. "
                    "Use doc_ids to restrict the search to specific documents."
                ),
            ),
            FunctionTool.from_defaults(
                fn=self.get_document_summary,
                name="get_document_summary",
                description="Return the cached summary of one document by doc_id.",
            ),
            FunctionTool.from_defaults(
                fn=self.compare_documents,
                name="compare_documents",
                description="Compare multiple documents in one server-side call.",
            ),
            FunctionTool.from_defaults(
                fn=self.list_documents,
                name="list_documents",
                description="List available documents and their metadata.",
            ),
            FunctionTool.from_defaults(
                fn=self.metadata_lookup,
                name="metadata_lookup",
                description="Look up metadata for a specific doc_id.",
            ),
        ]
