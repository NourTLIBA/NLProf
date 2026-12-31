"""Task router: sentence embedding + logistic regression (task 2.3).

The classifier is stored as plain JSON (weights and biases), so serving it needs
only numpy and the embedding model.
"""

import json
import re
from pathlib import Path

import numpy as np

MODEL_FILE = Path(__file__).parent / "model.json"
EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"

LONG = 20  # words; a longer request usually contains pasted text
_OPENING = re.compile(r"(.{8,120}?[:?])\s")
_ANSWER_CUE = re.compile(r"^\s*my (answer|solution|attempt|code|submission)\b.{0,60}", re.IGNORECASE | re.MULTILINE)


def instruction(text: str) -> str:
    """What the student asks, without the pasted slide, question or answer.

    The topic of a pasted text says nothing about the task, but it hid the instruction in the embedding.
    """
    if len(text.split()) <= LONG:
        return text
    line = text.strip().split("\n")[0]
    opening = _OPENING.match(line + " ")
    asked = opening.group(1) if opening else " ".join(line.split()[:LONG])
    cue = _ANSWER_CUE.search(text)
    return f"{asked} {cue.group(0).strip()}" if cue and cue.start() > 0 else asked


def load_embedder(name: str = EMBEDDER):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(name, device="cpu")
    return lambda texts: np.asarray(model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False))


class Router:
    """`embed` maps a list of texts to an array (n, dim); tests pass a stand-in."""

    def __init__(self, weights: dict, embed=None):
        self.labels = weights["labels"]
        self.coef = np.asarray(weights["coef"])
        self.bias = np.asarray(weights["bias"])
        self.embed = embed or load_embedder(weights["embedder"])

    @classmethod
    def load(cls, path: Path = MODEL_FILE, embed=None) -> "Router":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")), embed)

    def probabilities(self, texts: list[str]) -> np.ndarray:
        scores = self.embed([instruction(t) for t in texts]) @ self.coef.T + self.bias
        scores = np.exp(scores - scores.max(axis=1, keepdims=True))
        return scores / scores.sum(axis=1, keepdims=True)

    def route(self, text: str) -> tuple[str, float]:
        """The predicted task and its probability."""
        p = self.probabilities([text])[0]
        best = int(p.argmax())
        return self.labels[best], float(p[best])
