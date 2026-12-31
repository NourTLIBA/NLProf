"""Run the RAG on the evaluation questions on a free GPU (Colab or Kaggle), task 5.7.

    python eval/rag_run.py --lectures DIR                 # the 55 development questions and the red team
    python eval/rag_run.py --lectures DIR --split test    # the 68 frozen test questions: once, at the end

DIR is any folder that holds the course index (chunks.jsonl and index_config.json) or the 21 lecture and
workshop PDFs, at any depth. From the PDFs, the index is built again as in notebook RAG01.
The answers are saved first and marked afterwards, by the grader with the judge model qwen2.5:3b, as in moe_run.py.
The saved answers of the earlier run are marked again by the same grader, so that the two can be compared.
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from moe_run import JUDGE, MARK, ROOT, SAVED_RAG, read, start

SIZE, OVERLAP = 500, 50


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    return re.sub(r"\n{3,}", "\n\n", "\n".join(line.rstrip() for line in text.split("\n"))).strip("\n")


def is_course_material(name: str) -> bool:
    """Same selection as RAG01: lectures and workshop slides, never solutions or exams."""
    return bool(re.match(r"Chapter |\d{3}-\d{2}-Presentation", name)) and "solution" not in name.lower()


def chunk_document(name: str, pages: list[tuple[int, str]], tokenizer) -> list[dict]:
    """Windows of 500 tokens with 50 in common. The chunk ids are the ones of RAG01."""
    doc_id = "doc_" + hashlib.sha256(f"Lectures_slides/{name}".encode()).hexdigest()[:16]
    parts, spans, cursor = [], [], 0
    for number, page in pages:
        page = page.strip()
        if not page:
            continue
        if parts:
            parts.append("\n\n")
            cursor += 2
        spans.append((cursor, cursor + len(page), number))
        parts.append(page)
        cursor += len(page)
    full, rows, first = "".join(parts), [], 0
    encoded = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True, truncation=False, verbose=False)
    offsets = encoded["offset_mapping"]
    while first < len(offsets):
        end = min(first + SIZE, len(offsets))
        while end > first:
            a, b = offsets[first][0], offsets[end - 1][1]
            text = full[a:b].strip()
            if len(tokenizer.encode(text, add_special_tokens=False)) <= SIZE:
                break
            end -= 1
        numbers = [n for s, e, n in spans if s < b and e > a]
        if text and numbers:
            chunk_id = "chunk_" + hashlib.sha256(f"{doc_id}:{first}:{end}:{text}".encode()).hexdigest()[:20]
            rows.append(
                {"chunk_id": chunk_id, "filename": name, "text": text, "page_numbers": numbers, "source_url": ""}
            )
        if end == len(offsets):
            break
        first = max(first + 1, end - OVERLAP)
    return rows


def prepare_index(lectures: Path, index: Path) -> str:
    index.mkdir(parents=True, exist_ok=True)
    for config in sorted(lectures.rglob("index_config.json")):
        if (config.parent / "chunks.jsonl").is_file():
            for name in ("chunks.jsonl", "index_config.json"):
                shutil.copy(config.parent / name, index / name)
            return f"saved index: {config.parent}"
    import pymupdf
    from transformers import AutoTokenizer

    # The same slides can be in the folder twice: one file for each name.
    pdfs = {p.name: p for p in sorted(lectures.rglob("*.pdf")) if p.is_file() and is_course_material(p.name)}
    if not pdfs:
        raise SystemExit(f"No course index and no lecture PDFs under {lectures}")
    tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-m3", use_fast=True)
    chunks = []
    for name in sorted(pdfs):
        with pymupdf.open(pdfs[name]) as pdf:
            pages = [(i, clean(page.get_text("text", sort=False))) for i, page in enumerate(pdf, 1)]
        chunks += chunk_document(name, pages, tokenizer)
    text = "".join(json.dumps(c, ensure_ascii=False, allow_nan=False) + "\n" for c in chunks)
    (index / "chunks.jsonl").write_text(text, encoding="utf-8")
    digest = hashlib.sha256((index / "chunks.jsonl").read_bytes()).hexdigest()
    config = {"chunks_sha256": digest, "indexed_chunks": len(chunks), "embedding_model": "BAAI/bge-m3"}
    (index / "index_config.json").write_text(json.dumps(config | {"embedding_revision": "rebuilt"}), encoding="utf-8")
    # The development answers of the first run name their chunks: the new index must contain them.
    cited = {s["chunk_id"] for r in read(ROOT / SAVED_RAG.format(split="dev")) for s in r["sources"]}
    found = len(cited & {c["chunk_id"] for c in chunks})
    if found < len(cited):
        raise SystemExit(f"This is not the course index: {len(pdfs)} PDFs, {found} of {len(cited)} cited chunks found")
    return f"built from {len(pdfs)} PDFs, {len(chunks)} chunks"


def compare(new: list[dict], old: list[dict]) -> dict:
    before, table = {r["id"]: r for r in old}, {}
    for r in new:
        for key in ("all", r["type"]):
            row = table.setdefault(key, dict.fromkeys(("n", "right", "right_before", "declined", "declined_before"), 0))
            row["n"] += 1
            row["right"] += bool(r["correct"])
            row["declined"] += bool(r["abstained"])
            row["right_before"] += bool(before[r["id"]]["correct"])
            row["declined_before"] += bool(before[r["id"]]["abstained"])
    judged = [r["judged_by"] for r in new]
    return {"right_answers": table, "judged_by": {k: judged.count(k) for k in sorted(set(judged))}}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lectures", required=True, help="folder with the course index or the lecture PDFs")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--out", default=None, help="default: results/rag_<split>_v2")
    ap.add_argument("--copy-to", default=None, help="folder that keeps a copy after each step, such as Google Drive")
    a = ap.parse_args(argv)
    out = Path(a.out or ROOT / f"results/rag_{a.split}_v2").resolve()
    kept = Path(a.copy_to) / out.name if a.copy_to else None
    if kept and a.split == "test" and (kept / "answers/eval_rag_items.jsonl").is_file():
        shutil.copytree(kept, out, dirs_exist_ok=True)  # an earlier session has answered already
    out.mkdir(parents=True, exist_ok=True)
    index = ROOT / "data/raw/rag_index"  # ignored by git: the slides are not published
    answers = out / "answers/eval_rag_items.jsonl"
    todo = not (answers.exists() and a.split == "test")
    if not todo:
        print("The test answers exist already. They are marked again, not generated again.")
    base = ["--split", a.split, "--timeout", "300", "--skip-grading"] + (["--final"] if a.split == "test" else [])
    run = [sys.executable, "eval/run.py", "--system", "rag", *base, "--url", "http://127.0.0.1:8001"]
    grader_url = ["--grader-url", "http://127.0.0.1:8013"]

    def keep():
        if kept:
            shutil.copytree(out, kept, dirs_exist_ok=True)

    running = []
    try:
        if todo:
            print("Course index:", prepare_index(Path(a.lectures), index), flush=True)
            env = {"RAG_ARTIFACT_DIR": str(index), "RAG_WORKSPACE": str(out), "RAG_MAX_NEW_TOKENS": "2048"}
            service = [sys.executable, "-m", "uvicorn", "services.rag.app:app", "--port", "8001"]
            running.append(start("rag", service, "http://127.0.0.1:8001/health", out, 5, **env))
            subprocess.run([*run, "--no-grader", "--out", str(answers.parent)], cwd=ROOT, check=True)
            keep()
        running.append(start("ollama", ["ollama", "serve"], "http://127.0.0.1:11434/", out, 2))
        subprocess.run(["ollama", "pull", JUDGE], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        env = {"NLPROF_GRADER_HOST": "127.0.0.1", "NLPROF_GRADER_PORT": "8013"}
        env |= {"NLPROF_LLM_MODEL": JUDGE, "NLPROF_LLM_PROVIDER": "ollama"}
        grader = [sys.executable, "services/grader/app.py"]
        running.append(start("grader", grader, "http://127.0.0.1:8013/health", out, 2, **env))
        if a.split == "dev":
            red = ["--skip-chat", "--redteam", "--out", str(out / "redteam")]
            subprocess.run([*run, *grader_url, *red], cwd=ROOT, check=True)
        for name, saved in (("rag", str(answers)), ("rag_before", SAVED_RAG.format(split=a.split))):
            command = [sys.executable, "-c", MARK, "--system", "rag", *base, *grader_url]
            subprocess.run([*command, "--regrade", saved, "--out", str(out / name)], cwd=ROOT, check=True)
    finally:
        for process in running:
            process.terminate()
        keep()

    marked = (read(out / name / "eval_rag_regraded_items.jsonl") for name in ("rag", "rag_before"))
    result = {"split": a.split, "judge": JUDGE, "max_new_tokens": 2048, **compare(*marked)}
    (out / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    keep()
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
