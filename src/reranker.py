from __future__ import annotations

import logging
from typing import List, Optional

import requests
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, QueryBundle

from .config import Settings

logger = logging.getLogger(__name__)


class BGEReranker(BaseNodePostprocessor):
    """SiliconFlow BGE reranker with the same call shape as jicheng_xiugai.ipynb."""

    api_key: str
    endpoint: str
    model: str = "BAAI/bge-reranker-v2-m3"
    top_n: int = 3
    timeout: int = 15

    def _postprocess_nodes(
        self,
        nodes: List[NodeWithScore],
        query_bundle: Optional[QueryBundle] = None,
    ) -> List[NodeWithScore]:
        if not nodes:
            return []
        if query_bundle is None:
            raise ValueError("QueryBundle cannot be None")

        documents = [node.node.get_content() for node in nodes]
        payload = {
            "model": self.model,
            "query": query_bundle.query_str,
            "documents": documents,
            "top_n": min(self.top_n, len(documents)),
            "return_documents": False,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        response = requests.post(
            self.endpoint,
            headers=headers,
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        results = response.json()["results"]

        reranked_nodes: List[NodeWithScore] = []
        for item in results:
            index = item["index"]
            if not isinstance(index, int) or not 0 <= index < len(nodes):
                logger.warning("Ignore rerank result with invalid index: %s", index)
                continue
            reranked_nodes.append(
                NodeWithScore(
                    node=nodes[index].node,
                    score=item["relevance_score"],
                )
            )
        return reranked_nodes

    @classmethod
    def from_settings(cls, settings: Settings) -> "BGEReranker":
        return cls(
            api_key=settings.rerank_api_key,
            endpoint=settings.rerank_endpoint,
            model=settings.rerank_model,
            top_n=settings.rerank_top_n,
            timeout=settings.rerank_timeout,
        )
