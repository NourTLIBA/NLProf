"""Train router v1 and evaluate it on the held-out requests (task 2.3).

The regularisation strength is chosen by cross-validation on the training set,
grouped by template so that a phrasing is never in both parts. The held-out set
is used once, for the final numbers.

    python -m services.moe.router.train_router [--out results]

Needs: sentence-transformers, scikit-learn.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from services.moe.router.build_router_set import LABELS, build, read_heldout
from services.moe.router.router import EMBEDDER, MODEL_FILE, Router, load_embedder

GRID = (0.1, 1.0, 10.0, 100.0)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_score

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    embed = load_embedder()
    rows, held = build(), read_heldout()
    x, y = embed([r["text"] for r in rows]), np.array([r["label"] for r in rows])
    groups = [r["template"] for r in rows]
    cv = {
        c: cross_val_score(LogisticRegression(C=c, max_iter=5000), x, y, groups=groups, cv=GroupKFold(5)).mean()
        for c in GRID
    }
    best = max(cv, key=cv.get)
    clf = LogisticRegression(C=best, max_iter=5000).fit(x, y)
    order = [list(clf.classes_).index(label) for label in LABELS]
    weights = {
        "embedder": EMBEDDER,
        "labels": list(LABELS),
        "coef": clf.coef_[order].round(5).tolist(),
        "bias": clf.intercept_[order].round(5).tolist(),
    }
    MODEL_FILE.write_text(json.dumps(weights) + "\n", encoding="utf-8")

    router = Router.load(embed=embed)
    pred = [LABELS[i] for i in router.probabilities([r["text"] for r in held]).argmax(axis=1)]
    gold = [r["label"] for r in held]
    matrix = [[sum(g == t and p == q for g, p in zip(gold, pred, strict=True)) for q in LABELS] for t in LABELS]
    correct = sum(matrix[i][i] for i in range(len(LABELS)))
    low, high = wilson(correct, len(held))
    t0 = time.perf_counter()
    for r in held[:30]:
        router.route(r["text"])
    ms = (time.perf_counter() - t0) / 30 * 1000

    lines = [
        "# Router v1 (task 2.3)",
        "",
        f"**Held-out accuracy: {correct}/{len(held)} = {correct / len(held):.0%}** "
        f"(95% interval {low:.0%} to {high:.0%}; target 90%).",
        "",
        f"- Embeddings: `{EMBEDDER}`, then logistic regression with C = {best:g}.",
        f"- Training set: {len(rows)} template-based requests. Cross-validation on unseen templates: {cv[best]:.1%}.",
        f"- Routing time on a laptop CPU: {ms:.0f} ms per request.",
        "",
        "Confusion matrix on the held-out requests (rows: true task, columns: predicted task):",
        "",
        "| | " + " | ".join(LABELS) + " |",
        "|---" * (len(LABELS) + 1) + "|",
        *(f"| **{t}** | " + " | ".join(map(str, matrix[i])) + " |" for i, t in enumerate(LABELS)),
        "",
        "Misrouted requests:",
        "",
        *(f"- {t} → {p}: {r['text']}" for r, t, p in zip(held, gold, pred, strict=True) if t != p),
        "",
        "**Limits.** The held-out requests were written for this test by the same author as the training templates, "
        "not collected from students, and all are in English. Accuracy on real student requests may be lower.",
        "",
        "Reproduce: `python -m services.moe.router.train_router`",
    ]
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    (out / "router.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
