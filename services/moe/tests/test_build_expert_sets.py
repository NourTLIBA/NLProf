import json
import random
from pathlib import Path

from services.mock.fixtures import SEED_ITEM
from services.moe.data_prep.build_expert_sets import build, load_items, write
from services.moe.data_prep.synthetic_feedback import synthetic_submissions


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


def _item(item_id, question, **extra):
    return {**SEED_ITEM, "id": item_id, "question_md": question, "rubric_id": "RUB1", **extra}


def test_split_file_keeps_test_dev_and_excluded_items_out_of_training(tmp_path):
    items = [_item(i, f"Question {i}?") for i in ("A", "B", "C", "D", "E")]
    _jsonl(tmp_path / "data/qa/dataset_v1.jsonl", items)
    # the seed file repeats A, once with the same id and once under another id
    _jsonl(tmp_path / "data/qa/seed_v0.jsonl", [items[0], _item("A2", "Question A?")])
    split = {"A": "train", "A2": "train", "B": "dev", "C": "test", "D": "excluded"}  # E is missing on purpose
    (tmp_path / "data/split_v1").mkdir()
    (tmp_path / "data/split_v1/split.json").write_text(json.dumps({"split": split}))

    assert [(it["id"], it["split"]) for it in load_items(tmp_path)] == [("A", "train"), ("B", "dev")]

    dest = tmp_path / "experts"
    stats = write(build(tmp_path), dest)
    for expert in ("explainer", "exercise"):
        assert stats[expert] == 1 and stats[f"{expert}_dev"] == 1
        train = (dest / f"{expert}.jsonl").read_text(encoding="utf-8")
        assert "Question A?" in train
        assert not any(f"Question {i}?" in train for i in "BCDE")
    router = (dest / "router.jsonl").read_text(encoding="utf-8")
    assert not any(f"Question {i}?" in router for i in "CDE")


def test_nested_submissions_and_rubrics(tmp_path):
    _jsonl(tmp_path / "data/qa/dataset_v1.jsonl", [_item("A", "Question A?")])
    criteria = [{"name": "Main idea", "points": 1, "expected": "variance", "type": "concept"}]
    _jsonl(tmp_path / "data/rubrics/rubrics_v1.jsonl", [{"id": "RUB1", "criteria": criteria}])
    _jsonl(
        tmp_path / "eval/simulated_submissions.jsonl",
        [
            {
                "submission_id": "SUB1",
                "request": {"item_id": "A", "student_id": "S1", "answer_text": "My text", "answer_code": "x = 1"},
                "expected": {
                    "criteria": [{"name": "Main idea", "points": 1, "awarded": 0.5, "comment": "partly"}],
                    "feedback_md": "Say why.",
                },
            }
        ],
    )
    out = build(tmp_path)
    _, user, assistant = (m["content"] for m in out["feedback"][0]["messages"])
    assert "My text" in user and "x = 1" in user
    assert "0.5/1" in assistant and "Say why." in assistant
    assert json.loads(out["exercise"][0]["messages"][-1]["content"])["rubric"] == criteria


def test_items_outside_the_split_file_need_their_own_split(tmp_path):
    items = [_item("A", "QA?"), _item("B", "QB?", split="test"), _item("Q1", "QQ1?", split="train"), _item("Q2", "Q2?")]
    _jsonl(tmp_path / "data/qa/dataset_v1.jsonl", items)
    (tmp_path / "data/split_v1").mkdir()
    (tmp_path / "data/split_v1/split.json").write_text(json.dumps({"split": {"A": "test"}}))
    assert [it["id"] for it in load_items(tmp_path)] == ["Q1"]


def test_synthetic_feedback_is_consistent_and_uses_train_items_only():
    grid = [{"name": n, "points": 0.5, "expected": f"idea {n}", "type": "concept"} for n in "XY"]
    mcq = {
        "question_md": "Pick one.\n\nA. first\nB. second\nC. third",
        "reference_answer_md": "**B. second**\n\nBecause.",
        "type": "mcq",
        "rubric_id": "M",
        "split": "train",
    }
    items = [_item(f"M{i}", "", **mcq) for i in range(20)]
    items += [_item(f"P{i}", "Explain X and Y.", split="train", rubric_id="P") for i in range(20)]
    items += [_item("D1", "Explain X and Y.", split="dev", rubric_id="P")]
    rows = synthetic_submissions(items, {"M": grid[:1], "P": grid}, random.Random(0))
    assert len(rows) == 40 and all(r["synthetic"] for r in rows)
    for r in rows:
        marks = [c["awarded"] for c in r["criteria"]]
        if r["item_id"].startswith("M"):
            assert (marks == [0.5]) == r["answer_text"].startswith("B")
        else:
            assert marks == [0.5 if f"idea {n}" in r["answer_text"] else 0 for n in "XY"]


def test_written_summaries_are_joined_to_their_chunks(tmp_path):
    chunks = [{"id": f"c{i}", "text": f"Slide {i}", "source": "L10", "topic_ids": ["T09"]} for i in range(3)]
    _jsonl(tmp_path / "data/corpus/l10.jsonl", chunks)
    _jsonl(
        tmp_path / "data/summaries/l10.jsonl",
        [
            {"chunk_id": "c0", "summary_md": "Short 0", "split": "train"},
            {"chunk_id": "c1", "summary_md": "Short 1", "split": "dev"},
        ],
    )
    stats = write(build(tmp_path), tmp_path / "experts")
    assert (stats["summariser"], stats["summariser_dev"], stats["summariser_todo"]) == (1, 1, 1)
    row = json.loads((tmp_path / "experts/summariser.jsonl").read_text(encoding="utf-8"))
    assert "Slide 0" in row["messages"][1]["content"] and row["messages"][2]["content"] == "Short 0"


def test_no_test_question_of_the_real_data_reaches_the_expert_sets():
    root = Path(__file__).resolve().parents[3]
    test_file = root / "data/split_v1/test.jsonl"
    test_items = [json.loads(line) for line in test_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(test_items) == 68
    out = build(root)
    rows = json.dumps(
        [out[k] for k in ("explainer", "exercise", "feedback", "summariser", "router")], ensure_ascii=False
    )
    for item in test_items:
        code = item.get("code") or ""
        question = json.dumps(item["question_md"].strip(), ensure_ascii=False)[1:-1]
        assert question not in rows or (code and json.dumps(code, ensure_ascii=False)[1:-1] not in rows), item["id"]
