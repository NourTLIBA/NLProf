"""HTTP, retrieval, metadata, citation and contract checks without downloading models."""

import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from services.rag.app import create_app
from services.rag.generation import INSUFFICIENT, KNOWLEDGE_NOTE, UNCITED_NOTE, build_messages, cited_sources
from services.rag.retrieval import Retriever, rrf_scores, sha256_file, source_metadata


class StubGenerator:
    """Test double only: never used when serving the real app."""

    def __init__(self, answer="A bigram predicts a word using the previous word [S1]."):
        self.answer = answer
        self.calls = []

    def generate(self, message, history, task, level, hits):
        self.calls.append((message, history, task, level, hits))
        return self.answer


def write_fixture(directory):
    rows = [
        {
            "chunk_id": "chunk-a",
            "filename": "Chapter 03_Language Modeling.pdf",
            "text": "A bigram uses the previous word to predict the next word.",
            "page_numbers": [9, 10],
            "source_url": "https://example.test/l03",
        },
        {
            "chunk_id": "chunk-b",
            "filename": "Chapter 09_The Transformer.pdf",
            "text": "Self-attention uses query, key and value representations.",
            "page_numbers": [3],
            "source_url": "https://example.test/l09",
        },
        {
            "chunk_id": "chunk-c",
            "filename": "032-01-Presentation.pdf",
            "text": "Fine-tuning pretrained language models can adapt them to new tasks.",
            "page_numbers": [4],
            "source_url": "https://example.test/w32",
        },
    ]
    path = directory / "chunks.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (directory / "index_config.json").write_text(
        json.dumps(
            {
                "chunks_sha256": sha256_file(path),
                "indexed_chunks": len(rows),
                "embedding_model": "BAAI/bge-m3",
                "embedding_revision": "fixture",
            }
        ),
        encoding="utf-8",
    )


class RagTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        write_fixture(self.directory)
        self.retriever = Retriever(self.directory)

    def client(self, generator=None):
        client = TestClient(create_app(self.retriever, generator or StubGenerator()))
        self.addCleanup(client.__exit__, None, None, None)
        return client.__enter__()

    def test_health(self):
        response = self.client().get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["service"], "rag")
        self.assertEqual(response.json()["status"], "ok")

    def test_retrieve_and_descending_order(self):
        payload = self.client().post("/v1/retrieve", json={"query": "bigram", "k": 5}).json()
        hit = payload["chunks"][0]
        self.assertEqual(hit["id"], "chunk-a")
        self.assertEqual(hit["source"], "L03")
        self.assertEqual(hit["page"], 9)
        self.assertEqual(hit["page_numbers"], [9, 10])
        self.assertEqual(hit["topic_ids"], ["T03"])
        hits = self.retriever.retrieve("word attention fine tuning")
        self.assertEqual([h["score"] for h in hits], sorted((h["score"] for h in hits), reverse=True))

    def test_filters(self):
        client = self.client()
        response = client.post("/v1/retrieve", json={"query": "fine-tuning", "filters": ["T13"]})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["chunks"][0]["source"], "W32")
        self.assertEqual(self.retriever.retrieve("bigram", filters=["T08"]), [])
        self.assertEqual(client.post("/v1/retrieve", json={"query": "bigram", "filters": ["T99"]}).status_code, 422)

    def test_invalid_requests(self):
        client = self.client()
        for body in ({}, {"query": " "}, {"query": "bigram", "k": 0}, {"query": "bigram", "k": 51}):
            self.assertEqual(client.post("/v1/retrieve", json=body).status_code, 422)
        for body in ({"message": ""}, {"message": " "}, {"message": "hi", "task": "other"}):
            self.assertEqual(client.post("/v1/chat", json=body).status_code, 422)

    def test_chat_task_history_and_citations(self):
        generator = StubGenerator()
        client = self.client(generator)
        body = {
            "message": "What is a bigram?",
            "task": "explain",
            "level": "beginner",
            "history": [{"role": "user", "content": "Explain language modelling."}],
        }
        response = client.post("/v1/chat", json=body)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["expert"], "rag")
        self.assertEqual(data["task"], "explain")
        self.assertEqual(data["sources"][0]["doc"], "Chapter 03_Language Modeling.pdf")
        self.assertEqual(data["sources"][0]["page_numbers"], [9, 10])
        self.assertEqual(generator.calls[0][2:4], ("explain", "beginner"))
        self.assertEqual(generator.calls[0][1], body["history"])

    def test_empty_retrieval_does_not_call_model(self):
        generator = StubGenerator()
        data = self.client(generator).post("/v1/chat", json={"message": "zzzzzzzzzzz"}).json()
        self.assertEqual(data["answer_md"], INSUFFICIENT)
        self.assertEqual(data["sources"], [])
        self.assertEqual(generator.calls, [])

    def test_invalid_citation_is_not_returned(self):
        data = (
            self.client(StubGenerator("Invented claim [S99]."))
            .post(
                "/v1/chat",
                json={"message": "bigram"},
            )
            .json()
        )
        self.assertEqual(data["answer_md"], INSUFFICIENT)
        self.assertEqual(data["sources"], [])

    def test_uncited_answer_is_shown_with_a_note(self):
        data = (
            self.client(StubGenerator("Uncited claim."))
            .post(
                "/v1/chat",
                json={"message": "bigram"},
            )
            .json()
        )
        self.assertEqual(data["answer_md"], f"Uncited claim.\n\n{UNCITED_NOTE}")
        self.assertEqual(data["sources"], [])

    def test_empty_answer_is_withheld(self):
        data = self.client(StubGenerator("")).post("/v1/chat", json={"message": "bigram"}).json()
        self.assertEqual(data["answer_md"], INSUFFICIENT)

    def test_grouped_citations(self):
        hits = self.retriever.retrieve("bigram attention")
        sources, invalid = cited_sources("Answer [S1, S2].", hits)
        self.assertFalse(invalid)
        self.assertEqual(len(sources), 2)

    def test_artifact_integrity(self):
        with (self.directory / "chunks.jsonl").open("a") as f:
            f.write("\n")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            Retriever(self.directory)

    def test_topic_mappings(self):
        self.assertEqual(source_metadata("Chapter 19_Dependency Parsing.pdf")[:2], ("L19", ("T12",)))
        self.assertEqual(source_metadata("042-01-Presentation_light.pdf")[:2], ("W42", ("T09", "T17")))
        self.assertEqual(source_metadata("unknown.pdf")[:2], ("unknown.pdf", ()))

    def test_rrf(self):
        values = rrf_scores([1, 0], [0.0, 2.0])
        self.assertGreater(values[1], values[0])

    def test_prompt_task_and_data_delimiters(self):
        hits = self.retriever.retrieve("bigram")
        messages = build_messages("Tutor", "bigram", [], "exercise", "advanced", hits)
        self.assertIn("practice exercise", messages[0]["content"])
        self.assertIn('"citation": "S1"', messages[-1]["content"])
        # The reminder follows the question: in the system prompt alone, the model ignored it.
        self.assertTrue(messages[-1]["content"].endswith(f"bigram\n\n{KNOWLEDGE_NOTE}"))

    def test_shared_contract_when_repository_present(self):
        # Execute the team's actual validator when copied into the current repo.
        # Standalone delivery deliberately does not ship a replacement contract.
        try:
            from tests.contract import request_validator, response_validator
        except ImportError:
            self.skipTest("Team checkout not present; run again after syncing main")
        client = self.client()
        for path, method, body in (
            ("/health", "get", None),
            ("/v1/retrieve", "post", {"query": "bigram", "k": 5, "filters": ["T03"]}),
            ("/v1/chat", "post", {"message": "bigram", "task": "explain", "level": "beginner"}),
        ):
            if body is not None:
                self.assertEqual(request_validator(path, method, body), [])
            response = client.request(method, path, json=body)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response_validator(path, method, response.json()), [])


if __name__ == "__main__":
    unittest.main()
