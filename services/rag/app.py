"""Contract v1 API endpoints. Run from the repository root with uvicorn services.rag.app:app."""

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from services.request_check import refusal

from .generation import INSUFFICIENT, UNCITED_NOTE, PromptTooLong, QwenGenerator, cited_sources
from .retrieval import Retriever

logger = logging.getLogger(__name__)
Task = Literal["summarize", "explain", "exercise", "feedback", "general"]
Level = Literal["beginner", "intermediate", "advanced"]


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    history: list[Message] = Field(default_factory=list)
    task: Task = "general"
    level: Level = "intermediate"


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(default=5, ge=1, le=50)
    filters: list[str] = Field(default_factory=list)


def create_app(retriever=None, generator=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        workspace = Path(os.environ.get("RAG_WORKSPACE", "/data/nlprof")).expanduser()
        app.state.retriever = (
            retriever
            if retriever is not None
            else Retriever(
                Path(os.environ.get("RAG_ARTIFACT_DIR", str(workspace / "artifacts/baseline_v1"))),
                method=os.environ.get("RAG_RETRIEVAL_METHOD", "bm25"),
            )
        )
        app.state.generator = (
            generator
            if generator is not None
            else QwenGenerator(
                workspace,
                max_new_tokens=int(os.environ.get("RAG_MAX_NEW_TOKENS", "2048")),
                device=os.environ.get("RAG_GENERATION_DEVICE", "cuda"),
            )
        )
        yield

    app = FastAPI(title="NLProf RAG", version="1.0.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok", "service": "rag", "version": "1.0.0"}

    @app.post("/v1/retrieve")
    def retrieve(request: RetrieveRequest):
        try:
            return {"chunks": app.state.retriever.retrieve(request.query, request.k, request.filters)}
        except ValueError as exc:
            raise HTTPException(422, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Retrieval failed")
            raise HTTPException(503, detail="Retrieval unavailable; check service logs") from exc

    @app.post("/v1/chat")
    def chat(request: ChatRequest):
        start = time.perf_counter()
        if not request.message.strip():
            raise HTTPException(422, detail="Message must not be blank")
        if text := refusal(request.message):
            return {
                "answer_md": text,
                "sources": [],
                "task": request.task,
                "expert": "request check",
                "latency_ms": round((time.perf_counter() - start) * 1000),
            }
        previous = [m.content for m in request.history if m.role == "user"]
        # One previous user turn supports follow-ups; standalone queries are
        # ranked exactly as in the notebook.
        query = f"{previous[-1]}\n{request.message}" if previous else request.message
        history = [message.model_dump() for message in request.history]
        try:
            hits = app.state.retriever.retrieve(query, 5)
            if hits:
                answer = app.state.generator.generate(request.message, history, request.task, request.level, hits)
                sources, invalid = cited_sources(answer, hits)
                if invalid or not answer:
                    answer, sources = INSUFFICIENT, []
                elif not sources:
                    answer = f"{answer}\n\n{UNCITED_NOTE}"
            else:
                answer, sources = INSUFFICIENT, []
        except PromptTooLong as exc:
            raise HTTPException(413, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("RAG generation failed")
            raise HTTPException(503, detail="RAG unavailable; check service logs") from exc
        return {
            "answer_md": answer,
            "sources": sources,
            "task": request.task,
            "expert": "rag",
            "latency_ms": round((time.perf_counter() - start) * 1000),
        }

    return app


app = create_app()
