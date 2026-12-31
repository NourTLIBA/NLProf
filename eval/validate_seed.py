"""Validate the seed dataset (task 5.1).

Run from the repo root:   python eval/validate_seed.py
Needs:                    pip install jsonschema

Checks
  1. every item matches contracts/schemas/qa_item.json, every rubric matches rubric.json
  2. ids are unique, every rubric_id points to a real rubric (and no rubric is unused)
  3. 5 theory + 5 derivation + 5 code_debug + 5 code_output
  4. code_output: running `code` prints exactly the output quoted in the reference answer
  5. code_debug: the buggy `code` FAILS `tests`, the fixed code in the reference answer PASSES `tests`
  6. rubric points are positive and each rubric has at least one criterion
"""

import contextlib
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parent.parent
errors = []


def err(msg):
    errors.append(msg)
    print("  FAIL:", msg)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run(code, extra=""):
    buf = io.StringIO()
    ns = {}
    with contextlib.redirect_stdout(buf):
        exec(code + "\n" + extra, ns)
    return buf.getvalue().strip()


qa_schema = json.loads((ROOT / "contracts/schemas/qa_item.json").read_text(encoding="utf-8"))
rub_schema = json.loads((ROOT / "contracts/schemas/rubric.json").read_text(encoding="utf-8"))
items = read_jsonl(ROOT / "data/qa/seed_v0.jsonl")
rubrics = read_jsonl(ROOT / "data/rubrics/seed_rubrics.jsonl")

print(f"Loaded {len(items)} items and {len(rubrics)} rubrics")

# 1. schema
qv, rv = Draft202012Validator(qa_schema), Draft202012Validator(rub_schema)
for it in items:
    for e in qv.iter_errors(it):
        err(f"{it.get('id')}: schema: {e.message}")
for r in rubrics:
    for e in rv.iter_errors(r):
        err(f"{r.get('id')}: rubric schema: {e.message}")

# 2. ids and links
ids = [i["id"] for i in items]
if len(ids) != len(set(ids)):
    err("duplicate item ids")
rub_ids = {r["id"] for r in rubrics}
if len(rub_ids) != len(rubrics):
    err("duplicate rubric ids")
for it in items:
    if it["rubric_id"] not in rub_ids:
        err(f"{it['id']}: rubric_id {it['rubric_id']} not found")
unused = rub_ids - {i["rubric_id"] for i in items}
if unused:
    err(f"rubrics without item: {sorted(unused)}")

# 3. type counts
counts = Counter(i["type"] for i in items)
want = {"theory": 5, "derivation": 5, "code_debug": 5, "code_output": 5}
if counts != Counter(want):
    err(f"type counts {dict(counts)} != {want}")

# 6. rubric sanity
for r in rubrics:
    if not r["criteria"]:
        err(f"{r['id']}: no criteria")
    for c in r["criteria"]:
        if c["points"] <= 0:
            err(f"{r['id']}: non-positive points")

# 4 and 5. code items
for it in items:
    t = it["type"]
    if t in ("code_output", "code_debug") and not it.get("code"):
        err(f"{it['id']}: missing `code`")
    if t == "code_debug" and not it.get("tests"):
        err(f"{it['id']}: missing `tests`")
    if t == "code_output":
        out = run(it["code"])
        if out not in it["reference_answer_md"]:
            err(f"{it['id']}: running the code prints {out!r}, which is not in the reference answer")
        else:
            print(f"  ok  {it['id']}: output verified")
    if t == "code_debug":
        # buggy code must fail
        try:
            run(it["code"], it["tests"])
            err(f"{it['id']}: the buggy code PASSES the tests (it should fail)")
        except AssertionError:
            pass
        except Exception as e:  # a crash is not a clean failing test
            err(f"{it['id']}: buggy code crashed instead of failing a test: {e!r}")
        # fixed code (last python block of the reference answer) must pass
        blocks = re.findall(r"```python\n(.*?)```", it["reference_answer_md"], re.S)
        if not blocks:
            err(f"{it['id']}: no fixed code block in the reference answer")
            continue
        try:
            run(blocks[-1], it["tests"])
            print(f"  ok  {it['id']}: buggy fails, fixed passes")
        except Exception as e:
            err(f"{it['id']}: the fixed code fails the tests: {e!r}")

print()
if errors:
    print(f"{len(errors)} problem(s) found")
    sys.exit(1)
print("ALL CHECKS PASSED")
