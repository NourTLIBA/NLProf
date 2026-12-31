import json
from collections import Counter

import numpy as np

from services.moe.router.build_router_set import LABELS, build, read_heldout
from services.moe.router.router import MODEL_FILE, Router, instruction


def test_heldout_is_balanced_and_not_in_training():
    held = read_heldout()
    assert Counter(r["label"] for r in held) == dict.fromkeys(LABELS, 20)
    train = {r["text"].strip().lower() for r in build()}
    assert len({r["text"].strip().lower() for r in held}) == 100
    assert not train & {r["text"].strip().lower() for r in held}


def test_training_set_is_reproducible():
    assert build(seed=0) == build(seed=0)


def test_route_with_a_stand_in_embedder():
    weights = {"embedder": "-", "labels": ["explain", "exercise"], "coef": [[1, 0], [0, 1]], "bias": [0, 0]}
    router = Router(weights, embed=lambda texts: np.array([[0.0, 3.0]] * len(texts)))
    label, p = router.route("Quiz me")
    assert label == "exercise" and 0.9 < p < 1


def test_saved_model_has_one_row_per_label():
    w = json.loads(MODEL_FILE.read_text(encoding="utf-8"))
    assert w["labels"] == list(LABELS) and len(w["coef"]) == len(w["bias"]) == len(LABELS)


def test_a_pasted_text_does_not_reach_the_router():
    slide = "Dropout randomly removes units during training. " * 10
    assert instruction(f"Summarise this part of the course:\n\n{slide}") == "Summarise this part of the course:"
    assert instruction(f"Give me the key points: {slide}") == "Give me the key points:"
    assert instruction("Quiz me on dropout: easy, please") == "Quiz me on dropout: easy, please"
    graded = instruction(f"What does dropout do? {slide}\nMy answer: it removes units")
    assert graded == "What does dropout do? My answer: it removes units"
    assert len(instruction(slide).split()) == 20
