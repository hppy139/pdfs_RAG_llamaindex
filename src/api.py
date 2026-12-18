from __future__ import annotations

import logging
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .service import RAGService

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Enterprise Multi-PDF RAG API v2",
    version="2.0.0",
    description="Unified index + capability tools + query routing.",
)

_service: Optional[RAGService] = None


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    max_iterations: Optional[int] = Field(default=None, ge=1, le=20)


class AskResponse(BaseModel):
    answer: str
    sources: List[str] = Field(default_factory=list)
    elapsed_ms: int
    route: str


@app.on_event("startup")
async def startup() -> None:
    global _service
    _service = RAGService.from_env()
    logger.info(
        "RAG service started with %s documents, router=%s",
        len(_service.manifest),
        _service.router.describe(),
    )


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok" if _service is not None else "starting",
        "documents": len(_service.manifest) if _service else 0,
        "router": _service.router.describe() if _service else "unknown",
    }


@app.get("/documents")
async def documents() -> list[dict]:
    if _service is None:
        raise HTTPException(status_code=503, detail="RAG service is not ready")
    return [
        {
            "doc_id": doc.doc_id,
            "filename": doc.filename,
            "node_count": doc.node_count,
        }
        for doc in _service.manifest.values()
    ]


@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest) -> AskResponse:
    if _service is None:
        raise HTTPException(status_code=503, detail="RAG service is not ready")
    try:
        result = await _service.ask(request.question, request.max_iterations)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Question answering failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return AskResponse(**result.model_dump())
