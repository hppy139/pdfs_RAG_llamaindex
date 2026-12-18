from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.node_parser import SentenceSplitter
from llama_index.readers.file import PyMuPDFReader
from pydantic import BaseModel

from .config import Settings
from .summary_store import SummaryStore

logger = logging.getLogger(__name__)


def safe_doc_id(filename: str, sha256: str) -> str:
    """Build a stable document id from filename and content hash."""
    stem = Path(filename).stem
    base = re.sub(r"[^0-9A-Za-z]+", "_", stem).strip("_").lower() or "doc"
    return f"{base}_{sha256[:8]}"


class CorpusDocument(BaseModel):
    doc_id: str
    filename: str
    source_path: str
    sha256: str
    node_count: int
    updated_at: str


class CorpusStore:
    """Unified corpus index with document metadata, plus cached summaries."""

    def __init__(self, settings: Settings, embed_model, llm):
        self.settings = settings
        self.embed_model = embed_model
        self.llm = llm
        self.summary_store = SummaryStore(settings, llm)
        self.settings.corpus_dir.mkdir(parents=True, exist_ok=True)

    @property
    def manifest_path(self) -> Path:
        return self.settings.corpus_manifest

    def load_manifest(self) -> Dict[str, CorpusDocument]:
        if not self.manifest_path.exists():
            return {}
        data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return {key: CorpusDocument(**value) for key, value in data.items()}

    def save_manifest(self, records: Dict[str, CorpusDocument]) -> None:
        payload = {key: value.model_dump() for key, value in records.items()}
        self.manifest_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def iter_pdfs(self) -> List[Path]:
        return sorted(self.settings.data_dir.rglob("*.pdf"))

    def exists(self) -> bool:
        return (self.settings.corpus_dir / "docstore.json").exists()

    def build(self, force: bool = False) -> Dict[str, CorpusDocument]:
        pdfs = self.iter_pdfs()
        if not pdfs:
            logger.warning("No PDF files found under %s", self.settings.data_dir)
            return {}

        old_manifest = self.load_manifest()
        records: Dict[str, CorpusDocument] = {}
        all_nodes = []
        now = datetime.now(timezone.utc).isoformat()
        splitter = SentenceSplitter(chunk_size=self.settings.chunk_size)
        reader = PyMuPDFReader()

        for pdf_path in pdfs:
            pdf_path = pdf_path.resolve()
            sha256 = self._sha256(pdf_path)
            doc_id = safe_doc_id(pdf_path.name, sha256)
            existing = old_manifest.get(doc_id)

            documents = reader.load_data(file_path=str(pdf_path))
            nodes = splitter.get_nodes_from_documents(documents)
            for node in nodes:
                node.metadata.update(
                    {
                        "doc_id": doc_id,
                        "file_name": pdf_path.name,
                        "title": pdf_path.stem,
                        "source": str(pdf_path),
                    }
                )
            all_nodes.extend(nodes)

            if not (
                existing
                and existing.sha256 == sha256
                and self.summary_store.exists(doc_id)
                and not force
            ):
                self.summary_store.build(
                    doc_id=doc_id,
                    filename=pdf_path.name,
                    nodes=nodes,
                    max_chunks=self.settings.summary_max_chunks,
                )

            records[doc_id] = CorpusDocument(
                doc_id=doc_id,
                filename=pdf_path.name,
                source_path=str(pdf_path),
                sha256=sha256,
                node_count=len(nodes),
                updated_at=now,
            )

        storage_context = StorageContext.from_defaults()
        index = VectorStoreIndex(
            nodes=all_nodes,
            storage_context=storage_context,
            embed_model=self.embed_model,
        )
        storage_context.persist(persist_dir=str(self.settings.corpus_dir))
        self.save_manifest(records)
        logger.info("Built unified corpus index with %s nodes", len(all_nodes))
        return records

    def load_index(self):
        storage_context = StorageContext.from_defaults(
            persist_dir=str(self.settings.corpus_dir)
        )
        return load_index_from_storage(
            storage_context,
            embed_model=self.embed_model,
        )

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
