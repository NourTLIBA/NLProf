"""The whole website on one computer without a GPU, to try it with your own questions.

    python tools/local_demo.py                  # then open http://localhost:8501, stop with Ctrl+C

Both tutors share one small model (Qwen3-0.6B), so answers are much worse than those of the 4B model in the paper.
Nothing here is used for the evaluation: the services keep their settings, and only this program replaces the model
and the index. It needs torch, transformers and peft, and the text of the lectures in data/corpus/lectures.jsonl,
which is not in the repository.
"""

import argparse
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import uvicorn  # noqa: E402

from services.moe.app import create_app as moe_app  # noqa: E402
from services.moe.model import ExpertModel  # noqa: E402
from services.rag.app import create_app as rag_app  # noqa: E402
from services.rag.generation import DEFAULT_PROMPT, build_messages  # noqa: E402
from services.rag.retrieval import BM25, Chunk, Retriever  # noqa: E402

BASE = "Qwen/Qwen3-0.6B"


class LectureSearch(Retriever):
    """The BM25 search of the RAG service on the local text of the lectures, without the saved index."""

    def __init__(self, path: Path):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.method, self.chunks = "bm25", [chunk(row) for row in rows]
        self.bm25 = BM25([c.text for c in self.chunks])


def chunk(row: dict) -> Chunk:
    pages = row.get("page_numbers") or [row["page"]]
    topics = tuple(row.get("topic_ids") or ())
    return Chunk(row["id"], row["text"], row["source"], row["source"], tuple(pages), topics, None, "")


class RagAnswers:
    """The instructions of the RAG service, answered by the shared small model without an expert."""

    def __init__(self, model, limit: int):
        self.model, self.limit = model, limit

    def generate(self, message, history, task, level, hits) -> str:
        messages = build_messages(DEFAULT_PROMPT, message, history, task, level, hits)
        return self.model.generate("general", messages, self.limit)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8501, help="port of the website")
    ap.add_argument("--max-tokens", type=int, default=600, help="longest answer")
    ap.add_argument("--corpus", type=Path, default=ROOT / "data/corpus/lectures.jsonl")
    ap.add_argument("--adapters", type=Path, default=ROOT / "adapters/qwen3-0.6b")
    a = ap.parse_args()

    print("Loading the model...", flush=True)
    search = LectureSearch(a.corpus)
    model = ExpertModel(BASE, a.adapters, a.max_tokens, ["exercise", "summariser"])
    from services.moe.router.router import Router

    apps = {8001: rag_app(search, RagAnswers(model, a.max_tokens)), 8002: moe_app(model, Router.load())}
    for port, app in apps.items():
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
        threading.Thread(target=server.run, daemon=True).start()

    env = {**os.environ, "NLPROF_GRADER_HOST": "127.0.0.1", "NLPROF_GRADER_PORT": "8003"}
    env |= {f"NLPROF_{name}_URL": f"http://127.0.0.1:{port}" for name, port in (("RAG", 8001), ("MOE", 8002))}
    env |= {"NLPROF_GRADER_URL": "http://127.0.0.1:8003"}
    env.setdefault("NLPROF_LLM_PROVIDER", "none")  # multiple choice is marked without a judge model
    site = ["-m", "streamlit", "run", "services/frontend/app.py", "--server.address", "127.0.0.1"]
    site += ["--server.port", str(a.port), "--server.headless", "true"]
    parts = [subprocess.Popen([sys.executable, *cmd], cwd=ROOT, env=env) for cmd in (["services/grader/app.py"], site)]
    print(f"Open http://localhost:{a.port}", flush=True)
    try:
        parts[1].wait()
    except KeyboardInterrupt:
        pass
    finally:
        for part in parts:
            part.terminate()


if __name__ == "__main__":
    main()
