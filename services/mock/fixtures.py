"""Canned responses that satisfy contracts/openapi.yaml v1.

Owners replace these endpoints with their real service; until then the
front-end, the grader and the evaluation harness run against this mock.
"""

SEED_ITEM = {
    "id": "MOCK-001",
    "type": "theory",
    "topic_ids": ["T05"],
    "difficulty": 2,
    "question_md": "Why is the dot product in attention scaled by $\\frac{1}{\\sqrt{d_k}}$?",
    "reference_answer_md": (
        "For random vectors with unit-variance components, $q \\cdot k$ has variance $d_k$. "
        "Dividing by $\\sqrt{d_k}$ keeps the logits at unit variance so the softmax does not "
        "saturate and gradients stay useful."
    ),
    "rubric_id": "R-MOCK-001",
    "source": "L10",
}

CHAT_ANSWER = (
    "**Scaled dot-product attention** (mock answer)\n\n"
    "$$\\mathrm{Attention}(Q,K,V)=\\mathrm{softmax}\\left(\\frac{QK^\\top}{\\sqrt{d_k}}\\right)V$$\n\n"
    "```python\n"
    "import torch\n"
    "def attention(q, k, v):\n"
    "    scores = q @ k.transpose(-2, -1) / k.size(-1) ** 0.5\n"
    "    return scores.softmax(-1) @ v\n"
    "```\n"
)

CHUNK = {
    "id": "L10-p12-c0",
    "text": "Self-attention computes a weighted sum of value vectors ...",
    "source": "L10",
    "page": 12,
    "chapter": "Transformers",
    "topic_ids": ["T05"],
}

GRADE = {
    "score": 3.0,
    "max_score": 5.0,
    "criteria": [
        {"name": "Variance argument", "points": 3, "awarded": 2, "comment": "Mentions variance, no derivation."},
        {"name": "Softmax saturation", "points": 2, "awarded": 1, "comment": "Gradient effect not explained."},
    ],
    "feedback_md": "Good intuition. Show that $\\mathrm{Var}(q\\cdot k)=d_k$ to get full marks.",
    "plagiarism": {"flag": False, "similarity": 0.12, "match": ""},
}

STATS = {
    "n_submissions": 3,
    "per_topic": [
        {"topic_id": "T05", "mean_score": 0.6, "n": 2},
        {"topic_id": "T14", "mean_score": 0.8, "n": 1},
    ],
    "common_mistakes": [{"criterion": "Variance argument", "count": 2}],
    "plagiarism_flags": [],
}

BANNED = ("eval(", "exec(", "os.system", "subprocess", "socket", "requests.")
