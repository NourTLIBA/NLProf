"""Mock NLProf service implementing contracts/openapi.yaml v1 with canned data.

Run one process per role:  SERVICE=rag|moe|grader|all uvicorn app:app --port 8000
Only the endpoints owned by that role are mounted, so a wrong base URL fails fast.
"""

import copy
import os
import time

from fastapi import FastAPI
from fastapi.responses import JSONResponse

try:  # works both as `services.mock.app` (tests) and as `app` (Docker)
    from . import fixtures
except ImportError:  # pragma: no cover
    import fixtures

SERVICE = os.environ.get("SERVICE", "all")
ROUTES = {
    "rag": {"chat", "retrieve"},
    "moe": {"chat", "exercises"},
    "grader": {"grade", "verify", "answer-guard", "stats"},
}
ENABLED = set().union(*ROUTES.values()) if SERVICE == "all" else ROUTES[SERVICE]

app = FastAPI(title=f"NLProf mock ({SERVICE})", version="1.0.0")


def _bad(msg: str) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": msg})


def _grader_error(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": {"code": code, "message": message}})


@app.get("/health")
def health():
    return {"status": "ok", "service": SERVICE if SERVICE != "all" else "mock", "version": "mock-1.0.0"}


if "chat" in ENABLED:

    @app.post("/v1/chat")
    def chat(body: dict):
        if not body.get("message"):
            return _bad("message is required")
        t0 = time.perf_counter()
        task = body.get("task") or "explain"
        expert = "rag" if SERVICE == "rag" else f"mock-{task}"
        return {
            "answer_md": fixtures.CHAT_ANSWER,
            "sources": [{"doc": "L10", "page": 12, "score": 0.83}],
            "task": task,
            "expert": expert,
            "latency_ms": int((time.perf_counter() - t0) * 1000),
        }


if "retrieve" in ENABLED:

    @app.post("/v1/retrieve")
    def retrieve(body: dict):
        if not body.get("query"):
            return _bad("query is required")
        k = int(body.get("k", 5))
        chunks = []
        for i in range(k):
            c = copy.deepcopy(fixtures.CHUNK)
            c["id"] = f"L10-p12-c{i}"
            c["score"] = round(0.9 - 0.05 * i, 3)
            chunks.append(c)
        return {"chunks": chunks}


if "exercises" in ENABLED:

    @app.post("/v1/exercises")
    def exercises(body: dict):
        missing = [f for f in ("topic", "difficulty", "type") if f not in body]
        if missing:
            return _bad(f"missing: {missing}")
        qa_type = {"mcq": "mcq", "theory": "theory", "code": "code_debug"}[body["type"]]
        items = []
        for i in range(int(body.get("n", 3))):
            it = copy.deepcopy(fixtures.SEED_ITEM)
            it.update(id=f"GEN-{i:03d}", type=qa_type, difficulty=int(body["difficulty"]))
            items.append(it)
        return {"items": items}


if "grade" in ENABLED:

    @app.post("/v1/grade")
    def grade(body: dict):
        if not body.get("student_id"):
            return _grader_error(400, "bad_request", "student_id is required")
        return copy.deepcopy(fixtures.GRADE)


if "verify" in ENABLED:

    @app.post("/v1/verify")
    def verify(body: dict):
        if "content" not in body or "kind" not in body:
            return _grader_error(400, "bad_request", "content and kind are required")
        content = body.get("content", "")
        issues = []
        for n, line in enumerate(content.splitlines(), 1):
            for pat in fixtures.BANNED:
                if pat in line:
                    issues.append(
                        {
                            "rule": f"banned:{pat}",
                            "severity": "high",
                            "line": n,
                            "message": f"'{pat}' is not allowed in course code",
                        }
                    )
        return {"ok": not issues, "issues": issues}


if "answer-guard" in ENABLED:

    @app.post("/v1/answer-guard")
    def answer_guard(body: dict):
        if not any(body.get(k) is not None for k in ("question", "answer", "item_id", "item")):
            return _grader_error(400, "bad_request", "At least one of question, answer, item_id, or item is required.")
        return copy.deepcopy(fixtures.ANSWER_GUARD)


if "stats" in ENABLED:

    @app.get("/v1/stats")
    def stats():
        return copy.deepcopy(fixtures.STATS)
