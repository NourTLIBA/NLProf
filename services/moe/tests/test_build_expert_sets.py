import json

from services.mock.fixtures import SEED_ITEM
from services.moe.data_prep.build_expert_sets import build, write


def _jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_build_from_seed(tmp_path):
    test_item = {**SEED_ITEM, "id": "T-1", "split": "test"}
    _jsonl(tmp_path / "data/qa/seed.jsonl", [SEED_ITEM, test_item])
    _jsonl(
        tmp_path / "data/corpus/l10.jsonl",
        [{"id": "c1", "text": "Attention ...", "source": "L10", "page": 3, "topic_ids": ["T08"]}],
    )
    _jsonl(
        tmp_path / "data/submissions/s.jsonl",
        [
            {
                "item_id": SEED_ITEM["id"],
                "answer_text": "Because variance grows.",
                "criteria": [{"name": "Variance", "points": 3, "awarded": 2, "comment": "ok"}],
                "feedback_md": "Good.",
            }
        ],
    )

    out = build(tmp_path)
    assert len(out["explainer"]) == 1  # the test-split item is excluded
    assert len(out["exercise"]) == 1
    assert len(out["feedback"]) == 1 and "2/3" in out["feedback"][0]["messages"][-1]["content"]
    assert len(out["summariser_todo"]) == 1 and not out["summariser"]
    labels = {r["label"] for r in out["router"]}
    assert labels == {"explain", "exercise", "feedback", "summarize", "general"}
    for rec in out["explainer"] + out["exercise"] + out["feedback"]:
        assert [m["role"] for m in rec["messages"]] == ["system", "user", "assistant"]

    stats = write(out, tmp_path / "experts")
    assert stats["explainer"] == 1 and (tmp_path / "experts/router.jsonl").exists()


def test_empty_repo_is_fine(tmp_path):
    out = build(tmp_path)
    assert out["explainer"] == [] and {r["label"] for r in out["router"]} == {"general"}
