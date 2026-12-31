# services/rag

Approach A: ingestion, chunking, embeddings, FAISS retrieval, RAG generation. Implements /v1/chat and /v1/retrieve. Owner: Massa (WBS 3).

See docs/PLAN.md for tasks and contracts/openapi.yaml for the interface.

## Answers without a citation

When the passages do not cover an NLP question, the model answers from its own knowledge instead of declining. An answer that cites no passage is returned with a short note and an empty `sources` list. An answer that cites a passage that was not retrieved is still replaced by the "insufficient evidence" message.

`RAG_MAX_NEW_TOKENS` (default 2048) limits the length of an answer. On a T4, 768 tokens took about 58 seconds, so a full-length answer takes about 2.5 minutes: run `eval/run.py` with `--timeout 300`.
