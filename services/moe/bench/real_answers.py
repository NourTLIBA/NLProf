"""Save one real answer per expert through the API (step N19).

    NLPROF_MOE_MODEL=... NLPROF_MOE_ADAPTERS=... python -m services.moe.bench.real_answers --out results/moe_answers

Writes <out>.json and <out>.md. The router chooses the expert, as for a student.
"""

import argparse
import json
import os
import platform
from pathlib import Path

from fastapi.testclient import TestClient

from services.moe.app import create_app

PASSAGE = (
    "Overfitting means that a model fits its training data too closely, noise included, and does poorly on new text. "
    "Regularisation adds a penalty on large weights. Dropout randomly switches off units during training. "
    "Early stopping ends training when the loss on held-out data stops falling."
)
REQUESTS = [
    "Explain why attention scores are divided by the square root of the key dimension.",
    f"Give me the key points of this passage:\n\n{PASSAGE}",
    "Give me a medium theory exercise on n-gram language models.",
    "Grade my submission.\nQuestion: What does recall measure in text classification?\n"
    "My answer: Recall is the share of the predicted positives that are correct.",
    "Hi, what can you help me with?",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/moe_answers")
    a = ap.parse_args()
    with TestClient(create_app()) as client:
        rows = [
            {"message": m, **client.post("/v1/chat", json={"message": m}).raise_for_status().json()} for m in REQUESTS
        ]
        body = {"topic": "T03", "difficulty": 2, "type": "theory", "n": 1}
        reply = client.post("/v1/exercises", json=body)
        exercise = {"request": body, "status": reply.status_code, "response": reply.json()}
    report = {
        "model": os.environ["NLPROF_MOE_MODEL"],
        "machine": platform.processor(),
        "chat": rows,
        "exercise": exercise,
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    parts = [
        f"# Real answers of the MoE service\n\nModel: `{report['model']}`. Raw output, not corrected or selected.\n"
    ]
    for r in rows:
        parts.append(
            f"## Expert: {r['expert']}\n\nTask chosen by the router: **{r['task']}**. "
            f"Time: {r['latency_ms'] / 1000:.1f} s.\n\n**Student:** {r['message']}\n\n**NLProf:**\n\n{r['answer_md']}\n"
        )
    parts.append(
        f"## `/v1/exercises`\n\nStatus: {exercise['status']}.\n\n```json\n"
        f"{json.dumps(exercise['response'], indent=2, ensure_ascii=False)}\n```\n"
    )
    out.with_suffix(".md").write_text("\n".join(parts), encoding="utf-8")
    print(out.with_suffix(".md"))


if __name__ == "__main__":
    main()
