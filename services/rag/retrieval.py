"""Read-only loading of baseline artifacts and configurable retrieval."""

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from threading import RLock

# Document-level tags from main/docs/knowledge-graph/INDEX.md (contract v1).
LECTURE_TOPICS = {
    1: ("T01",),
    2: ("T02",),
    3: ("T03",),
    4: ("T04",),
    5: ("T04",),
    6: ("T05",),
    7: ("T06",),
    8: ("T07",),
    9: ("T08",),
    10: ("T09",),
    11: ("T10",),
    14: ("T11",),
    18: ("T12",),
    19: ("T12",),
}
WORKSHOP_TOPICS = {
    "011-01": ("W11", ("T01",)),
    "012-01": ("W12", ("T01", "T05")),
    "021-01": ("W21", ("T05", "T06")),
    "022-01": ("W22", ("T19",)),
    "032-01": ("W32", ("T09", "T13")),
    "042-01": ("W42", ("T09", "T17")),
    "051-01": ("W51", ("T14",)),
}
METHODS = ("bm25", "dense", "hybrid")


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def lexical_tokens(text: str) -> list[str]:
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())


def source_metadata(filename: str) -> tuple[str, tuple[str, ...], str | None]:
    """Use the team's resource identifiers, with a filename fallback."""
    chapter = re.match(r"Chapter\s+(\d+)", filename, flags=re.IGNORECASE)
    if chapter:
        number = int(chapter.group(1))
        if number in LECTURE_TOPICS:
            return f"L{number:02d}", LECTURE_TOPICS[number], f"{number:02d}"
    for prefix, (resource_id, topics) in WORKSHOP_TOPICS.items():
        if filename.startswith(prefix + "-Presentation"):
            return resource_id, topics, None
    return filename, (), None


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    filename: str
    source: str
    pages: tuple[int, ...]
    topic_ids: tuple[str, ...]
    chapter: str | None
    source_url: str

    @classmethod
    def from_record(cls, row: dict) -> "Chunk":
        filename = row["filename"]
        pages = tuple(row["page_numbers"])
        if not pages or any(type(p) is not int or p < 1 for p in pages):
            raise ValueError("Chunk has invalid PDF page numbers")
        if list(pages) != sorted(set(pages)):
            raise ValueError("Chunk page numbers must be sorted and unique")
        if not row["chunk_id"] or not row["text"].strip():
            raise ValueError("Empty chunk id or text")
        source, topics, chapter = source_metadata(filename)
        return cls(
            row["chunk_id"],
            row["text"],
            filename,
            source,
            pages,
            topics,
            chapter,
            row.get("source_url") or "",
        )

    def payload(self, score: float) -> dict:
        # The contract has a singular page; expose the first PDF page plus the
        # full page list as an additive field. The original chunk ID is unchanged.
        value = {
            "id": self.id,
            "text": self.text,
            "source": self.source,
            "page": self.pages[0],
            "topic_ids": list(self.topic_ids),
            "score": score,
            "filename": self.filename,
            "page_numbers": list(self.pages),
            "source_url": self.source_url,
        }
        if self.chapter is not None:
            value["chapter"] = self.chapter
        return value


class BM25:
    """Same lexical formula and parameters as Notebook 02 (k1=1.5, b=0.75)."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.counts = [Counter(lexical_tokens(text)) for text in texts]
        lengths = [sum(count.values()) for count in self.counts]
        if not lengths or sum(lengths) == 0:
            raise ValueError("BM25 needs a nonempty corpus")
        avg = sum(lengths) / len(lengths)
        df = Counter(word for count in self.counts for word in count)
        self.idf = {word: math.log1p((len(lengths) - freq + 0.5) / (freq + 0.5)) for word, freq in df.items()}
        self.norm = [k1 * (1 - b + b * length / avg) for length in lengths]
        self.k1 = k1

    def scores(self, query: str) -> list[float]:
        scores = [0.0] * len(self.counts)
        for word in sorted(set(lexical_tokens(query))):
            if word not in self.idf:
                continue
            for idx, count in enumerate(self.counts):
                tf = count[word]
                if tf:
                    scores[idx] += self.idf[word] * tf * (self.k1 + 1) / (tf + self.norm[idx])
        return scores


def descending_order(scores: list[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda idx: -scores[idx])


def rrf_scores(dense_order: list[int], lexical_scores: list[float], k: int = 60) -> list[float]:
    scores = [0.0] * len(lexical_scores)
    for rank, idx in enumerate(dense_order, start=1):
        scores[idx] += 1 / (k + rank)
    for rank, idx in enumerate(descending_order(lexical_scores), start=1):
        if lexical_scores[idx] > 0:
            scores[idx] += 1 / (k + rank)
    return scores


class DenseRetriever:
    """Load FAISS and the saved BGE revision only when dense retrieval is needed."""

    def __init__(self, directory: Path, config: dict):
        import faiss
        import torch
        from sentence_transformers import SentenceTransformer

        path = directory / "index.faiss"
        if sha256_file(path) != config["index_sha256"]:
            raise ValueError("FAISS hash mismatch")
        self.index = faiss.read_index(str(path))
        if (
            self.index.ntotal != config["indexed_chunks"]
            or self.index.d != 1024
            or self.index.metric_type != faiss.METRIC_INNER_PRODUCT
            or not isinstance(self.index, faiss.IndexFlatIP)
        ):
            raise ValueError("Saved index does not match baseline configuration")
        self.model = SentenceTransformer(
            config["embedding_model"],
            revision=config["embedding_revision"],
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        self.model.max_seq_length = config["max_seq_length"]
        if torch.cuda.is_available() and config["dtype"] == "float16":
            self.model.half()
        self.model.eval()
        self.lock = RLock()

    def rank(self, query: str) -> tuple[list[int], list[float]]:
        import faiss
        import numpy as np

        with self.lock:
            vector = self.model.encode(
                [query],
                normalize_embeddings=False,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            vector = np.ascontiguousarray(vector, dtype=np.float32)
            if not np.isfinite(vector).all() or np.linalg.norm(vector) == 0:
                raise RuntimeError("Invalid query embedding")
            faiss.normalize_L2(vector)
            scores, indices = self.index.search(vector, self.index.ntotal)
        order = [int(idx) for idx in indices[0]]
        if sorted(order) != list(range(self.index.ntotal)):
            raise RuntimeError("FAISS ranking is not a full permutation")
        values = [0.0] * self.index.ntotal
        for idx, score in zip(order, scores[0], strict=True):
            values[idx] = float(score)
        return order, values


class Retriever:
    def __init__(self, directory: Path, method: str = "bm25"):
        if method not in METHODS:
            raise ValueError(f"Unsupported retrieval method: {method}")
        self.method = method
        self.directory = directory
        self.config = json.loads((directory / "index_config.json").read_text(encoding="utf-8"))
        chunk_path = directory / "chunks.jsonl"
        # Both baseline JSONL copies use the same writer and ordering.
        if sha256_file(chunk_path) != self.config["chunks_sha256"]:
            raise ValueError("Chunk hash mismatch; use the original matching indexed chunks")
        self.chunks = [
            Chunk.from_record(json.loads(line))
            for line in chunk_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if (
            not self.chunks
            or len(self.chunks) != self.config["indexed_chunks"]
            or len({c.id for c in self.chunks}) != len(self.chunks)
        ):
            raise ValueError("Chunk count or ID mismatch")
        if self.config["embedding_model"] != "BAAI/bge-m3" or not self.config["embedding_revision"]:
            raise ValueError("Expected saved BGE-M3 model and revision")
        self.bm25 = BM25([c.text for c in self.chunks])
        self.dense = None
        self.lock = RLock()

    def retrieve(self, query: str, k: int = 5, filters: list[str] | None = None) -> list[dict]:
        if not query.strip() or not 1 <= k <= 50:
            raise ValueError("Query must be nonempty; k must be 1..50")
        lexical = self.bm25.scores(query)
        if self.method == "bm25":
            scores = lexical
            order = descending_order(scores)
        else:
            with self.lock:
                if self.dense is None:
                    self.dense = DenseRetriever(self.directory, self.config)
            order, scores = self.dense.rank(query)
            if self.method == "hybrid":
                scores = rrf_scores(order, lexical)
                order = descending_order(scores)
        topics = set(filters or ())
        if any(not re.fullmatch(r"T(?:0[1-9]|1[0-9]|20)", topic) for topic in topics):
            raise ValueError("Filters must be topic IDs T01..T20")
        result = []
        for idx in order:
            chunk = self.chunks[idx]
            if topics and not topics.intersection(chunk.topic_ids):
                continue
            # Do not expose arbitrary zero-score lexical ties as evidence.
            if self.method == "bm25" and scores[idx] <= 0:
                continue
            result.append(chunk.payload(scores[idx]))
            if len(result) >= k:
                break
        return result
