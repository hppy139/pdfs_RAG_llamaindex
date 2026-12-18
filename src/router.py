from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional

from .config import Settings
from .corpus import CorpusDocument


class Route(str, Enum):
    DIRECT = "direct"
    SUMMARY = "summary"
    COMPARISON = "comparison"
    AGENT = "agent"


class QueryRouter:
    """Rule-based query router: simple questions bypass the Agent."""

    COMPARISON_KEYWORDS = (
        "compare",
        "comparison",
        "versus",
        " vs ",
        "difference",
        "better than",
        "比较",
        "对比",
        "区别",
        "哪个更好",
    )
    SUMMARY_KEYWORDS = (
        "summarize",
        "summary",
        "overview",
        "main idea",
        "摘要",
        "总结",
        "概述",
        "主要内容",
    )
    AGENT_KEYWORDS = (
        "step by step",
        "analyze",
        "why and how",
        "逐步",
        "分析",
        "推理",
    )

    def __init__(self, settings: Settings, manifest: Dict[str, CorpusDocument]):
        self.settings = settings
        self.manifest = manifest

    def infer_doc_ids(self, question: str) -> List[str]:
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
        return found

    def route(self, question: str) -> Route:
        if not self.settings.enable_router:
            return Route.AGENT

        question_lower = question.lower()

        if any(keyword in question_lower for keyword in self.COMPARISON_KEYWORDS):
            return Route.COMPARISON
        if len(self.infer_doc_ids(question)) >= 2:
            return Route.COMPARISON
        if any(keyword in question_lower for keyword in self.SUMMARY_KEYWORDS):
            return Route.SUMMARY
        if any(keyword in question_lower for keyword in self.AGENT_KEYWORDS):
            return Route.AGENT
        return Route.DIRECT

    def describe(self) -> str:
        return "enabled" if self.settings.enable_router else "disabled"
