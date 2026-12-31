"""Cut the lecture PDFs into chunks for the summariser set (task 2.2, step N10).

    python -m services.moe.data_prep.make_chunks --pdfs <folder with L01.pdf, L02.pdf, ...>

The file names are the resource ids of docs/knowledge-graph/INDEX.md, which links each
lecture on Drive. Writes data/corpus/lectures.jsonl (contracts/schemas/chunk.json). That
file holds the text of the slides, so it stays out of Git; the summaries written for the
chunks are in data/summaries/lectures.jsonl and are joined by chunk id.

Needs: pymupdf.
"""

import argparse
import json
import re
from pathlib import Path

TOPIC = {
    "L01": "T01",
    "L02": "T02",
    "L03": "T03",
    "L04": "T04",
    "L05": "T04",
    "L06": "T05",
    "L07": "T06",
    "L08": "T07",
    "L09": "T08",
    "L10": "T09",
    "L11": "T10",
    "L14": "T11",
    "L18": "T12",
    "L19": "T12",
}
MIN_WORDS = 170


def clean(text: str) -> str:
    """Slide text without private-use bullet glyphs, page numbers and empty lines."""
    text = re.sub(r"[\ue000-\uf8ff]", "-", text).replace("\u200b", "").replace("\xad", "")
    lines = (re.sub(r"\s+", " ", line).strip() for line in text.splitlines())
    return "\n".join(line for line in lines if re.search(r"[^\W\d_]", line) or re.search(r"\d.*\d", line))


def chunk_pages(pages: list[str], source: str, min_words: int = MIN_WORDS) -> list[dict]:
    """Consecutive slides are joined until a chunk has at least `min_words` words."""
    chunks, parts, first = [], [], None
    for number, page in enumerate(pages, 1):
        text = clean(page)
        if len(text.split()) < 8:  # title or picture only
            continue
        first = first or number
        parts.append(text)
        if sum(len(p.split()) for p in parts) >= min_words:
            chunks.append((first, parts))
            parts, first = [], None
    if parts and sum(len(p.split()) for p in parts) >= min_words // 2:
        chunks.append((first, parts))
    return [
        {
            "id": f"{source}-p{page:03d}",
            "text": "\n\n".join(texts),
            "source": source,
            "page": page,
            "topic_ids": [TOPIC[source]],
        }
        for page, texts in chunks
    ]


def main():
    import pymupdf

    ap = argparse.ArgumentParser()
    ap.add_argument("--pdfs", required=True)
    ap.add_argument("--out", default="data/corpus/lectures.jsonl")
    a = ap.parse_args()
    rows = []
    for source in TOPIC:
        path = Path(a.pdfs) / f"{source}.pdf"
        if not path.exists():
            print(f"{source}: missing, skipped")
            continue
        with pymupdf.open(path) as pdf:
            found = chunk_pages([page.get_text() for page in pdf], source)
        print(f"{source}: {len(found)} chunks")
        rows += found
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"{len(rows)} chunks written to {out}")


if __name__ == "__main__":
    main()
