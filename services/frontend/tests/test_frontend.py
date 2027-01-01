import csv
import io
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from services.frontend import api, bank, gradebook, render
from services.mock.app import app as mock_app
from tests.contract import request_validator

RESULT = {
    "score": 1.0,
    "max_score": 2.0,
    "criteria": [{"name": "Idea", "points": 2, "awarded": 1, "comment": "Half."}],
    "feedback_md": "Say more.",
    "plagiarism": {"flag": False, "similarity": 0.1},
}


@pytest.fixture(autouse=True)
def own_gradebook(tmp_path, monkeypatch):
    monkeypatch.setenv("NLPROF_GRADEBOOK", str(tmp_path / "marks.db"))
    monkeypatch.delenv("NLPROF_INSTRUCTOR_CODE", raising=False)


@pytest.fixture
def services(monkeypatch):
    """The three services, answered by the shared mock. Returns the list of calls."""
    client, calls = TestClient(mock_app), []

    def request(method, url, json=None, timeout=None):
        path = httpx.URL(url).path
        calls.append((path, json))
        return client.request(method, path, json=json)

    monkeypatch.setattr(api.httpx, "request", request)
    return calls


def _mark(topic="T03", difficulty=1, score=1.0, student="s1", item_id="Q1", **result):
    item = {"id": item_id, "type": "theory", "topic_ids": [topic], "difficulty": difficulty, "source": "E07"}
    gradebook.add(student, item, {**RESULT, "score": score, **result})


# --- texts ---------------------------------------------------------------


def test_latex_delimiters_are_rewritten_outside_code_only():
    text = r"Here \( x^2 \) and \[ y \]" + "\n```python\nre.sub(r'\\(a\\)', '', s)\n```\nand `\\(b\\)`"
    out = render.markdown(text)
    assert "$x^2$" in out and "$$ y $$" in out
    assert r"re.sub(r'\(a\)', '', s)" in out and r"`\(b\)`" in out


def test_python_blocks():
    assert render.python_blocks("a\n```python\nx = 1\n```\n```\nplain\n```") == ["x = 1"]


# --- service errors ------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "text"),
    [
        ({"error": {"code": "provider_unavailable", "message": "No judge."}}, "No judge."),
        ({"detail": "No language model is loaded"}, "No language model is loaded"),
        ({"detail": [{"loc": ["body"]}]}, "HTTP 503"),
        (["odd"], "HTTP 503"),
    ],
)
def test_error_messages_come_from_the_service(monkeypatch, body, text):
    monkeypatch.setattr(api.httpx, "request", lambda *a, **k: httpx.Response(503, json=body))
    with pytest.raises(api.ServiceError, match=text) as caught:
        api.stats()
    assert caught.value.status == 503


def test_an_offline_service_is_reported(monkeypatch):
    def refuse(*a, **k):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(api.httpx, "request", refuse)
    assert api.health("rag") is None
    with pytest.raises(api.ServiceError, match="cannot be reached"):
        api.chat("rag", "Hi", [], None, "beginner")


# --- question bank -------------------------------------------------------


def test_the_bank_never_shows_a_test_question():
    test_ids = {q["id"] for q in bank._read(bank.DATA / "split_v1/test.jsonl")}
    shown = {q["id"] for q in bank.questions()}
    assert len(test_ids) == 68 and len(shown) == 260 + 55 + 45 and not shown & test_ids


def test_every_question_of_the_bank_makes_a_valid_grading_request():
    for q in bank.questions():
        body = bank.submission(q, "s1", "B", is_code=q["type"] == "code_debug")
        assert request_validator("/v1/grade", "post", body) == [], q["id"]


def test_an_mcq_is_marked_by_exact_match_with_all_its_points():
    items = [q for q in bank.questions() if bank.key_letter(q)]
    assert len(items) > 50
    for q in items:
        assert bank.key_letter(q) in bank.options(q), q["id"]
        (line,) = bank.submission(q, "s1", "A")["rubric"]["criteria"]
        assert line["evaluation_method"] == "exact_match" and line["expected_elements"] == [bank.key_letter(q)]
        assert line["points"] == pytest.approx(sum(c["points"] for c in q["criteria"]))


def test_options_are_split_from_the_question():
    item = {"type": "mcq", "question_md": "Pick one.\n\nA. first\n(B) second"}
    assert bank.stem(item) == "Pick one." and bank.options(item) == {"A": "first", "B": "second"}
    for q in bank.questions():
        assert bank.stem(q), q["id"]
        if q["type"] == "mcq":
            assert "".join(bank.options(q)) in "ABCDEFGH", q["id"]


def test_the_closest_difficulty_is_used():
    assert {q["difficulty"] for q in bank.nearest("T14", "mcq", 1)} == {2}
    assert bank.nearest("T01", "theory", 1) == []


def test_key_letter_needs_one_clear_option():
    def key(text):
        return bank.key_letter({"type": "mcq", "reference_answer_md": text})

    assert [key(t) for t in ("**B. second**", "(C) x", "A and C", "A, C", "Because")] == ["B", "C", None, None, None]


# --- gradebook -----------------------------------------------------------


def test_scores_by_topic_and_common_mistakes():
    _mark("T03", score=2.0, criteria=[{"name": "Idea", "points": 2, "awarded": 2, "comment": ""}])
    _mark("T03", score=1.0, item_id="Q2")
    _mark("T08", score=0.0, item_id="Q3", criteria=[{"name": "Mask", "points": 2, "awarded": 0, "comment": ""}])
    marks = gradebook.rows()
    assert gradebook.by_topic(marks) == {"T03": (0.75, 2), "T08": (0.0, 1)}
    worst = [(m["criterion"], m["points lost"]) for m in gradebook.common_mistakes(marks)]
    assert worst == [("Mask", 1), ("Idea", 0.5)]
    assert gradebook.rows("someone else") == []


@pytest.mark.parametrize(
    ("difficulty", "score", "expected"),
    [(1, 2.0, ("T03", 2)), (2, 1.0, ("T03", 2)), (2, 0.0, ("T03", 1)), (1, 0.0, ("T03", 1)), (3, 2.0, None)],
)
def test_the_suggested_difficulty_follows_the_marks(difficulty, score, expected):
    _mark(difficulty=difficulty, score=score)
    assert gradebook.suggestion("s1") == expected


def test_the_weakest_topic_is_suggested():
    _mark("T03", score=2.0)
    _mark("T08", score=1.0)
    assert gradebook.suggestion("s1")[0] == "T08" and gradebook.suggestion("new") is None


def test_csv_cannot_start_a_formula():
    _mark(student="=HYPERLINK(1)")
    (row,) = csv.DictReader(io.StringIO(gradebook.to_csv(gradebook.rows())))
    assert row["student"] == "'=HYPERLINK(1)" and row["topic_ids"] == "T03"


# --- pages ---------------------------------------------------------------

testing = pytest.importorskip("streamlit.testing.v1")


def _exercises():
    from services.frontend.views import exercises

    exercises.page()


def _chat():
    from services.frontend.views import chat

    chat.page()


def _quiz():
    from services.frontend.views import quiz

    quiz.page()


def _dashboard():
    from services.frontend.views import dashboard

    dashboard.page()


def _button(page, label):
    return next(b for b in page.button if b.label == label)


def _texts(page):
    return " ".join(m.value for m in page.markdown)


def test_every_page_opens_from_its_own_address(services):
    page = testing.AppTest.from_file("../app.py", default_timeout=30).run()
    assert not page.exception and page.title[0].value == "NLProf"
    assert "Two tutors, one language model" in [h.value for h in page.subheader]


def test_home_shows_the_scores_of_both_tutors_or_none(monkeypatch, tmp_path):
    from services.frontend.views import home

    monkeypatch.setattr(home, "RESULTS", tmp_path / "test.json")
    assert home.scores() is None
    (tmp_path / "test.json").write_text('{"rag": {"right": 1, "n": 4}}', encoding="utf-8")
    assert home.scores() is None  # never the score of one tutor alone
    both = '{"rag": {"right": 1, "n": 4}, "moe": {"right": 2, "n": 4}}'
    (tmp_path / "test.json").write_text(both, encoding="utf-8")
    assert home.scores() == {"rag": (1, 4), "moe": (2, 4)}


def test_sources_keep_the_number_used_in_the_answer():
    from services.frontend.views.chat import source_lines

    first = {"doc": "L03", "page": 9, "page_numbers": [9, 10], "citation_id": "S1"}
    assert source_lines([first, {"doc": "L08"}, {"doc": "L08"}]) == ["**S1** L03, pages 9 to 10", "L08"]


def test_chat_with_one_tutor(services):
    page = testing.AppTest.from_function(_chat, default_timeout=30)
    page.session_state["approach"] = "moe"
    page.run()
    page.chat_input[0].set_value("What is attention?").run()
    assert not page.exception
    assert "Scaled dot-product attention" in _texts(page) and "L10, page 12" in _texts(page)
    assert any("passed the safety check" in c.value for c in page.caption)
    assert any(c.value.startswith("MoE, expert: mock-explain") for c in page.caption)
    page.chat_input[0].set_value("And why?").run()
    chats = [body for path, body in services if path == "/v1/chat"]
    assert [m["role"] for m in chats[1]["history"]] == ["user", "assistant"] and "task" not in chats[0]
    assert all(request_validator("/v1/chat", "post", body) == [] for body in chats)


def test_both_tutors_get_the_same_question_and_their_own_history(monkeypatch):
    calls = []

    def chat(approach, message, history, task, level):
        calls.append((approach, message, history))
        return {"answer_md": f"{approach} says {len(calls)}"}

    monkeypatch.setattr(api, "chat", chat)
    page = testing.AppTest.from_function(_chat, default_timeout=30).run()
    page.chat_input[0].set_value("Q1").run()
    page.chat_input[0].set_value("Q2").run()
    assert not page.exception and sorted(a for a, *_ in calls) == ["moe", "moe", "rag", "rag"]
    for approach, message, history in calls[2:]:
        assert message == "Q2" and history[0]["content"] == "Q1" and history[1]["content"].startswith(approach)
    assert "**RAG**" in _texts(page) and "**MoE**" in _texts(page)


def test_one_tutor_offline_does_not_hide_the_other(monkeypatch):
    def chat(approach, *rest):
        if approach == "rag":
            raise api.ServiceError("offline")
        return {"answer_md": "From the MoE"}

    monkeypatch.setattr(api, "chat", chat)
    page = testing.AppTest.from_function(_chat, default_timeout=30).run()
    page.chat_input[0].set_value("Q1").run()
    assert "offline" in page.error[0].value and "From the MoE" in _texts(page)
    page.chat_input[0].set_value("Q2").run()
    assert not page.exception


def test_a_question_without_answer_can_be_sent_again(monkeypatch):
    def offline(*a):
        raise api.ServiceError("offline")

    monkeypatch.setattr(api, "chat", offline)
    page = testing.AppTest.from_function(_chat, default_timeout=30).run()
    page.chat_input[0].set_value("My long question").run()
    assert len(page.error) == 2 and "My long question" in _texts(page)
    monkeypatch.setattr(api, "chat", lambda *a: {"answer_md": "Here it is"})
    _button(page, "Try again").click().run()
    assert not page.error and "Here it is" in _texts(page)


def test_exercise_page_from_question_to_saved_mark(services):
    page = testing.AppTest.from_function(_exercises, default_timeout=30)
    page.session_state["student"] = "s1"
    page.run()
    page.selectbox(key="topic").set_value("T04")
    page.selectbox(key="difficulty").set_value(1)
    _button(page, "Get a question").click().run()
    assert not page.exception
    page.radio[-1].set_value("A")
    _button(page, "Submit").click().run()
    assert not page.exception and "**3 out of 5**" in _texts(page)
    assert len(gradebook.rows("s1")) == 1


def test_a_generated_question_is_labelled(services):
    page = testing.AppTest.from_function(_exercises, default_timeout=30).run()
    page.session_state["origin"] = "generated"
    page.selectbox(key="kind").set_value("theory")
    _button(page, "Get a question").click().run()
    assert not page.exception and any("dot product" in m.value for m in page.markdown)
    assert ("/v1/exercises", {"topic": "T01", "difficulty": 1, "type": "theory", "n": 1}) in services


def test_without_a_judge_the_student_sees_the_reference_and_no_mark_is_saved(monkeypatch, services):
    def no_judge(body):
        raise api.ServiceError("No judge.", 503)

    monkeypatch.setattr(api, "grade", no_judge)
    page = testing.AppTest.from_function(_exercises, default_timeout=30)
    page.session_state["student"] = "s1"
    page.run()
    page.selectbox(key="topic").set_value("T03")
    page.selectbox(key="kind").set_value("theory")
    _button(page, "Get a question").click().run()
    page.text_area[0].set_value("My answer")
    _button(page, "Submit").click().run()
    assert not page.exception and "was not marked" in page.warning[0].value
    assert gradebook.rows() == []


def test_quiz_questions_are_different_and_close_to_the_level():
    picked = bank.quiz(["T03", "T08"], ["mcq"], 1, 10)
    assert len({q["id"] for q in picked}) == len(picked) == 10
    assert all(q["type"] == "mcq" and {"T03", "T08"} & set(q["topic_ids"]) for q in picked)
    easy = len([q for q in bank.questions() if q["type"] == "mcq" and q["difficulty"] == 1])
    assert sum(q["difficulty"] == 1 for q in bank.quiz([], ["mcq"], 1, 10)) == min(10, easy)


def _taken_quiz(items, answers):
    page = testing.AppTest.from_function(_quiz, default_timeout=30)
    page.session_state["student"] = "s1"
    page.session_state["quiz"] = {"items": items, "level": 1, "n": len(items), "number": 1}
    page.run()
    for i, answer in enumerate(answers, 1):
        if answer:
            page.session_state[f"quiz1_{i}"] = answer
    _button(page, "Submit the quiz").click().run()
    assert not page.exception
    return page


def test_quiz_counts_empty_as_wrong_and_leaves_out_what_was_not_marked(monkeypatch):
    mcq = [q for q in bank.questions() if bank.key_letter(q)][:2]
    theory = next(q for q in bank.questions() if q["type"] == "theory")

    def grade(body):
        if body.get("item_id") or body["item"]["type"] != "mcq":
            raise api.ServiceError("No judge.", 503)
        return {**RESULT, "score": 2.0}

    monkeypatch.setattr(api, "grade", grade)
    page = _taken_quiz([*mcq, theory], ["A", None, "My answer"])
    assert page.metric[0].value == "50%"  # one right, one empty, and one that could not be marked
    assert "1 of 3 questions marked. 1 left empty" in " ".join(c.value for c in page.caption)
    assert len(gradebook.rows("s1")) == 1


def test_quiz_keeps_the_answers_when_the_name_is_missing(services):
    mcq = [q for q in bank.questions() if bank.key_letter(q)][:1]
    page = testing.AppTest.from_function(_quiz, default_timeout=30)
    page.session_state["quiz"] = {"items": mcq, "level": 1, "n": 1, "number": 1}
    page.run()
    page.radio[0].set_value("A")
    _button(page, "Submit the quiz").click().run()
    assert "Write your name" in page.error[0].value and page.radio[0].value == "A"


def test_marks_by_student():
    _mark("T03", score=2, student="a")
    _mark("T04", score=0, student="b")
    _mark("T08", score=2, student="b")
    first, second = gradebook.by_student(gradebook.rows())
    assert (first["student"], first["answers"], first["average"], first["weakest topic"]) == ("b", 2, 0.5, "T04")
    assert second["average"] == 1


def test_dashboard(services):
    assert "No marks yet" in testing.AppTest.from_function(_dashboard, default_timeout=30).run().markdown[0].value
    _mark(plagiarism={"flag": True, "similarity": 0.9})
    page = testing.AppTest.from_function(_dashboard, default_timeout=30).run()
    assert not page.exception
    assert [m.value for m in page.metric] == ["1", "1", "50%", "1"]


def test_dashboard_code(services, monkeypatch):
    monkeypatch.setenv("NLPROF_INSTRUCTOR_CODE", "sesame")
    _mark()
    page = testing.AppTest.from_function(_dashboard, default_timeout=30).run()
    assert not page.metric
    page.text_input[0].set_value("wrong").run()
    assert not page.metric and page.error
    page.text_input[0].set_value("sesame").run()
    assert page.metric and not page.exception


# --- hosted site (docs/hosting.md) ---------------------------------------


@pytest.fixture
def no_tutor(services, monkeypatch, tmp_path):
    from services.frontend.views import chat

    monkeypatch.setattr(chat, "SAVED", tmp_path / "none.jsonl")
    monkeypatch.setitem(api.URLS, "rag", "")
    monkeypatch.setitem(api.URLS, "moe", " ")
    return services


def test_chat_without_a_tutor_says_so(no_tutor):
    page = testing.AppTest.from_function(_chat, default_timeout=30).run()
    assert not page.exception and "No tutor is connected" in page.info[0].value
    assert not page.chat_input
    with pytest.raises(api.ServiceError, match="not connected"):
        api.chat("rag", "Hi", [], None, "beginner")
    assert all(path == "/health" for path, _ in no_tutor)


def test_without_a_tutor_the_saved_answers_of_both_are_shown(no_tutor, monkeypatch, tmp_path):
    from services.frontend.views import chat

    def answer(text, right):
        source = [{"doc": "L03", "page": 4}]
        return {"answer_md": text, "sources": source, "expert": "rag", "latency_ms": 1000, "correct": right}

    test_id = bank._read(bank.DATA / "split_v1/test.jsonl")[0]["id"]
    ids = [bank.questions()[0]["id"], test_id]
    lines = [{"id": i, "rag": answer("From the RAG", True), "moe": answer("From the MoE", False)} for i in ids]
    (tmp_path / "saved.jsonl").write_text("\n".join(map(json.dumps, lines)), encoding="utf-8")
    monkeypatch.setattr(chat, "SAVED", tmp_path / "saved.jsonl")
    assert list(chat.saved_answers()) == ids[:1]  # a test question is never shown
    page = testing.AppTest.from_function(_chat, default_timeout=30).run()
    assert not page.exception and not page.chat_input
    assert "From the RAG" in _texts(page) and "From the MoE" in _texts(page)
    assert "**RAG** · marked right" in _texts(page) and "**MoE** · marked wrong" in _texts(page)


def test_one_connected_tutor_is_the_only_choice(services, monkeypatch):
    monkeypatch.setitem(api.URLS, "rag", "")
    page = testing.AppTest.from_function(_chat, default_timeout=30).run()
    page.chat_input[0].set_value("What is attention?").run()
    assert not page.exception and not page.error
    assert any("MoE" in c.value for c in page.caption) and "**RAG**" not in _texts(page)


def test_a_public_dashboard_without_a_code_is_closed(services, monkeypatch):
    _mark()
    monkeypatch.setenv("NLPROF_PUBLIC", "1")
    page = testing.AppTest.from_function(_dashboard, default_timeout=30).run()
    assert "closed" in page.info[0].value and not page.dataframe
