from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from llama_index.core import SummaryIndex
from llama_index.core.schema import BaseNode

from .config import Settings

logger = logging.getLogger(__name__)


class SummaryStore:
    """Precomputed, cached document summaries generated at ingest time."""

    def __init__(self, settings: Settings, llm):
        self.settings = settings
        self.llm = llm
        self.dir = settings.summaries_dir
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, doc_id: str) -> Path:
        return self.dir / f"{doc_id}.json"

    def exists(self, doc_id: str) -> bool:
        return self.path(doc_id).exists()

    def load(self, doc_id: str) -> Optional[dict]:
        path = self.path(doc_id)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def build(
        self,
        doc_id: str,
        filename: str,
        nodes: List[BaseNode],
        max_chunks: Optional[int] = None,
    ) -> dict:
        limit = max_chunks or self.settings.summary_max_chunks
        selected = nodes[:limit]
        if not selected:
            summary = ""
        else:
            index = SummaryIndex(nodes=selected)
            query_engine = index.as_query_engine(
                llm=self.llm,
                response_mode="compact",
            )
            summary = str(
                query_engine.query(
                    "Summarize this document concisely, including its main problem, "
                    "method, and key conclusion."
                )
            )

        payload = {
            "doc_id": doc_id,
            "filename": filename,
            "summary": summary,
            "source_chunk_count": len(selected),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self.path(doc_id).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("Built summary for %s from %s chunks", filename, len(selected))
        return payload
