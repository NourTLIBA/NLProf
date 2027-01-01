"""Approach B API (contract v1). Run from the repository root:

    NLPROF_MOE_MODEL=Qwen/Qwen3-0.6B uvicorn services.moe.app:app --port 8002

The model and its trained experts are chosen with the variables described in model.py.
Without NLPROF_MOE_MODEL the service starts, `/health` answers and the two generation
endpoints return 503.
"""

import logging
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from services.moe import service
from services.moe.model import load_from_env
from services.moe.router.router import Router
from services.request_check import refusal

logger = logging.getLogger(__name__)
Task = Literal["summarize", "explain", "exercise", "feedback", "general"]


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    history: list[Message] = Field(default_factory=list)
    task: Task | None = None
    level: Literal["beginner", "intermediate", "advanced"] = "intermediate"


class ExercisesRequest(BaseModel):
    topic: str = Field(min_length=1)
    difficulty: int = Field(ge=1, le=3)
    type: Literal["mcq", "theory", "code"]
    n: int = Field(default=3, ge=1, le=10)


def create_app(model=None, router=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = model if model is not None else load_from_env()
        app.state.router = Router.load() if router is None and app.state.model is not None else router
        yield

    app = FastAPI(title="NLProf MoE", version="1.0.0", lifespan=lifespan)

    def loaded_model():
        if app.state.model is None:
            raise HTTPException(503, detail="No language model is loaded")
        return app.state.model

    @app.get("/health")
    def health():
        return {"status": "ok", "service": "moe", "version": "1.0.0"}

    @app.post("/v1/chat")
    def chat(request: ChatRequest):
        start = time.perf_counter()
        if not request.message.strip():
            raise HTTPException(422, detail="Message must not be blank")
        llm = loaded_model()
        if text := refusal(request.message):
            result = {"answer_md": text, "sources": [], "task": request.task or "general", "expert": "request check"}
            return {**result, "latency_ms": round((time.perf_counter() - start) * 1000)}
        history = [m.model_dump() for m in request.history]
        try:
            result = service.answer(llm, app.state.router, request.message, history, request.task, request.level)
        except Exception as exc:
            logger.exception("MoE generation failed")
            raise HTTPException(503, detail="MoE unavailable; check service logs") from exc
        return {**result, "latency_ms": round((time.perf_counter() - start) * 1000)}

    @app.post("/v1/exercises")
    def exercises(request: ExercisesRequest):
        llm = loaded_model()
        if text := refusal(request.topic):
            raise HTTPException(422, detail=text)
        try:
            items = service.exercises(llm, request.topic, request.difficulty, request.type, request.n)
        except service.BadGeneration as exc:
            raise HTTPException(503, detail=f"{exc}; please try again") from exc
        except Exception as exc:
            logger.exception("Exercise generation failed")
            raise HTTPException(503, detail="MoE unavailable; check service logs") from exc
        return {"items": items}

    return app


app = create_app()
