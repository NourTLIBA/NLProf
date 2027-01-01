import inspect
import json

import pytest
from fastapi.testclient import TestClient

from services.moe import service
from services.moe.app import create_app
from services.moe.model import REVISIONS
from services.moe.service import EXPERT_OF_TASK, option_letter, topic_id
from services.rag.generation import QwenGenerator
from tests.contract import request_validator, response_validator

EXERCISE = {
    "question_md": "What is a bigram?",
    "reference_answer_md": "Two consecutive tokens.",
    "rubric": [{"name": "Definition", "points": 1, "expected": "two tokens", "type": "concept"}, {"name": "no points"}],
}


class StandInModel:
    """Test double: returns fixed texts and records the calls."""

    def __init__(self, *texts, trained=True):
        self.texts, self.is_trained, self.calls, self.limits = list(texts), trained, [], []

    def trained(self, expert):
        return self.is_trained

    def generate(self, expert, messages, max_new_tokens):
        self.calls.append((expert, messages))
        self.limits.append(max_new_tokens)
        return self.texts.pop(0) if len(self.texts) > 1 else self.texts[0]


class StandInRouter:
    def route(self, text):
        return "summarize", 0.9


def client(model):
    return TestClient(create_app(model, StandInRouter()))


def test_chat_uses_the_router_and_matches_the_contract():
    model = StandInModel("Three key ideas.")
    with client(model) as c:
        r = c.post("/v1/chat", json={"message": "Recap please", "history": [{"role": "user", "content": "Hi"}]})
    assert r.status_code == 200 and response_validator("/v1/chat", "post", r.json()) == []
    assert (r.json()["task"], r.json()["expert"]) == ("summarize", "summariser")
    expert, messages = model.calls[0]
    assert expert == "summariser" and [m["role"] for m in messages] == ["system", "user", "user"]


@pytest.mark.parametrize("task", EXPERT_OF_TASK)
def test_the_task_hint_overrides_the_router(task):
    model = StandInModel("text")
    with client(model) as c:
        r = c.post("/v1/chat", json={"message": "Hello", "task": task})
    assert r.json()["task"] == task and model.calls[0][0] == EXPERT_OF_TASK[task]


def test_answers_may_be_as_long_as_those_of_the_rag():
    model = StandInModel("A long derivation.")
    with client(model) as c:
        c.post("/v1/chat", json={"message": "Derive it"})
    rag_limit = inspect.signature(QwenGenerator.__init__).parameters["max_new_tokens"].default
    assert model.limits == [rag_limit]


def test_untrained_experts_are_labelled():
    with client(StandInModel("text", trained=False)) as c:
        assert c.post("/v1/chat", json={"message": "Hello"}).json()["expert"] == "summariser (base model)"


def test_chat_exercise_shows_the_question_without_the_answer():
    with client(StandInModel(json.dumps(EXERCISE))) as c:
        r = c.post("/v1/chat", json={"message": "Quiz me", "task": "exercise"})
    assert r.json()["answer_md"] == EXERCISE["question_md"]


def test_exercises_match_the_contract_and_carry_a_marking_grid():
    model = StandInModel("```json\n" + json.dumps(EXERCISE) + "\n```")
    with client(model) as c:
        r = c.post("/v1/exercises", json={"topic": "T03", "difficulty": 1, "type": "theory", "n": 2})
    assert r.status_code == 200 and response_validator("/v1/exercises", "post", r.json()) == []
    items = r.json()["items"]
    assert len({i["id"] for i in items}) == 2 and items[0]["topic_ids"] == ["T03"]
    assert [c["name"] for c in items[0]["rubric"]["criteria"]] == ["Definition"]
    assert "n-gram language models" in model.calls[0][1][-1]["content"]
    assert EXERCISE["question_md"] in model.calls[1][1][-1]["content"]  # the second one must differ


@pytest.mark.parametrize("kind", ["theory", "code", "mcq"])
@pytest.mark.parametrize("grid", [EXERCISE["rubric"], [], "none"])
def test_the_marking_grid_is_accepted_by_the_grader(kind, grid):
    with client(StandInModel(json.dumps({**EXERCISE, "rubric": grid}))) as c:
        body = {"topic": "T03", "difficulty": 1, "type": kind, "n": 1}
        item = c.post("/v1/exercises", json=body).json()["items"][0]
    rubric = item.pop("rubric")
    assert rubric["rubric_id"] == item["rubric_id"]
    request = {"student_id": "s1", "item": item, "rubric": rubric, "answer_text": "two tokens"}
    assert request_validator("/v1/grade", "post", request) == []


def test_mcq_with_a_key_is_marked_by_exact_match():
    mcq = {**EXERCISE, "reference_answer_md": "**B**: because of the chain rule."}
    with client(StandInModel(json.dumps(mcq))) as c:
        r = c.post("/v1/exercises", json={"topic": "T03", "difficulty": 1, "type": "mcq", "n": 1})
    (line,) = r.json()["items"][0]["rubric"]["criteria"]
    assert (line["evaluation_method"], line["expected_elements"]) == ("exact_match", ["B"])


def test_option_letter():
    answers = ["B", "(c) smoothing", "The correct answer is D.", "Answer: a", "Because it is", "All of them"]
    assert [option_letter(a) for a in answers] == ["B", "C", "D", "A", None, None]


def test_a_bad_exercise_is_retried_then_reported():
    body = {"topic": "parsing", "difficulty": 2, "type": "mcq", "n": 1}
    with client(StandInModel("not json", json.dumps(EXERCISE))) as c:
        assert c.post("/v1/exercises", json=body).status_code == 200
    with client(StandInModel("not json")) as c:
        assert c.post("/v1/exercises", json=body).status_code == 503


def test_without_a_model_only_health_works(monkeypatch):
    monkeypatch.delenv("NLPROF_MOE_MODEL", raising=False)
    with TestClient(create_app()) as c:
        assert response_validator("/health", "get", c.get("/health").json()) == []
        assert c.post("/v1/chat", json={"message": "Hello"}).status_code == 503


def test_invalid_requests_are_refused():
    with client(StandInModel("text")) as c:
        assert c.post("/v1/chat", json={"message": " "}).status_code == 422
        assert c.post("/v1/exercises", json={"topic": "T03", "difficulty": 4, "type": "mcq"}).status_code == 422


def test_topic_id():
    assert (topic_id("t08"), topic_id("Transformers"), topic_id("cooking")) == ("T08", "T08", None)


def test_same_rules_as_the_rag():
    from services.rag.generation import DEFAULT_PROMPT, LLM_MODEL, LLM_REVISION

    flat = " ".join(DEFAULT_PROMPT.split())
    for sentence in service.RULES.replace("\n", " ").split(". "):
        assert sentence.rstrip(".") in flat
    assert REVISIONS[LLM_MODEL] == LLM_REVISION


@pytest.mark.parametrize("trained", [True, False])
def test_rules_in_the_prompt(trained):
    seen = []

    class Model:
        def trained(self, expert):
            return trained

        def generate(self, expert, messages, max_new_tokens):
            seen.append(messages[0]["content"])
            return "text"

    service.answer(Model(), None, "TL;DR please", [], "summarize", "beginner")
    assert service.SAFETY in seen[0]
    assert ("For a calculation" in seen[0]) is not trained
