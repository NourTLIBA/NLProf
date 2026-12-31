"""Integration smoke test (task 1.4).

Calls every endpoint of every running service and checks each response
against contracts/openapi.yaml. Standard library only, plus jsonschema
and PyYAML when available (full schema check); otherwise status codes only.

    docker compose up -d --build
    python tools/smoke_test.py            # default ports 8001/8002/8003
    python tools/smoke_test.py --rag http://host:8001 --moe ... --grader ...

Exit code 0 when everything passes. Paste the output into docs/integration.md.
"""

import argparse
import datetime as dt
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# An MCQ sent with its marking grid: every grader can mark it, without a language model or a registered question.
MCQ = {
    "student_id": "smoke-test",
    "item": {
        "id": "SMOKE-1",
        "type": "mcq",
        "topic_ids": ["T08"],
        "difficulty": 1,
        "question_md": "What do attention scores measure?\n\nA. Similarity of query and key\nB. Sentence length",
        "reference_answer_md": "A",
        "rubric_id": "SMOKE-R1",
        "source": "smoke",
    },
    "rubric": {
        "rubric_id": "SMOKE-R1",
        "total_points": 1,
        "criteria": [
            {
                "id": "c1",
                "name": "Correct option",
                "points": 1,
                "evaluation_method": "exact_match",
                "expected_elements": ["A"],
            }
        ],
    },
    "answer_text": "A",
}

CALLS = {
    "rag": [
        ("GET", "/health", None),
        ("POST", "/v1/chat", {"message": "What is attention?", "task": "explain"}),
        ("POST", "/v1/retrieve", {"query": "attention", "k": 3}),
    ],
    "moe": [
        ("GET", "/health", None),
        ("POST", "/v1/chat", {"message": "Summarise lecture 10", "task": "summarize"}),
        ("POST", "/v1/exercises", {"topic": "T05", "difficulty": 2, "type": "theory", "n": 2}),
    ],
    "grader": [
        ("GET", "/health", None),
        ("POST", "/v1/grade", MCQ),
        ("POST", "/v1/verify", {"content": "import os\nos.system('ls')", "kind": "code"}),
        ("POST", "/v1/answer-guard", {"question": "What is attention?", "answer": "Scaled dot-product."}),
        ("GET", "/v1/stats", None),
    ],
}


def _validator():
    try:
        from tests.contract import response_validator
    except Exception:  # jsonschema / yaml missing
        return None
    return response_validator


def call(base, method, path, body, timeout=60):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rag", default="http://localhost:8001")
    ap.add_argument("--moe", default="http://localhost:8002")
    ap.add_argument("--grader", default="http://localhost:8003")
    ap.add_argument("--timeout", type=float, default=60, help="seconds per call; a model on a CPU needs more")
    args = ap.parse_args()
    validate = _validator()
    failures = 0
    print(f"# Smoke test {dt.datetime.now():%Y-%m-%d %H:%M} (schema check: {'on' if validate else 'off'})")
    for svc, calls in CALLS.items():
        base = getattr(args, svc)
        for method, path, body in calls:
            try:
                status, out = call(base, method, path, body, args.timeout)
                errs = validate(path, method, out) if validate else []
                ok = status == 200 and not errs
                note = "" if ok else f" {errs[:2]}"
            except Exception as e:  # noqa: BLE001
                ok, note = False, f" {type(e).__name__}: {e}"
            failures += not ok
            print(f"- [{'x' if ok else ' '}] {svc:6} {method:4} {path}{note}")
    print(f"\n{'PASS' if not failures else f'FAIL ({failures})'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
