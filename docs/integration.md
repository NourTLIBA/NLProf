# Integration log (task 1.4)

Every Saturday and Tuesday: merge open PRs into `main`, then run

```bash
docker compose up -d --build --wait
python tools/smoke_test.py
docker compose down
```

and paste the output below (newest first). CI runs the same smoke test on every push.

## 2026-12-31 (real MoE and grader, RAG still a mock)

Run on a laptop without a GPU, services started directly, not in containers. MoE: `Qwen/Qwen3-0.6B` with no trained expert loaded. Grader: no language model judge, no Docker sandbox. The grading call is now a multiple choice question sent with its marking grid, which any grader can mark.

```bash
NLPROF_MOE_MODEL=Qwen/Qwen3-0.6B uvicorn services.moe.app:app --port 8002
NLPROF_GRADER_PORT=8003 python services/grader/app.py
SERVICE=rag uvicorn services.mock.app:app --port 8001
python tools/smoke_test.py --timeout 600
```

```
# Smoke test 2026-12-31 12:26 (schema check: on)
- [x] rag    GET  /health
- [x] rag    POST /v1/chat
- [x] rag    POST /v1/retrieve
- [x] moe    GET  /health
- [x] moe    POST /v1/chat
- [x] moe    POST /v1/exercises
- [x] grader GET  /health
- [x] grader POST /v1/grade
- [x] grader POST /v1/verify
- [x] grader POST /v1/answer-guard
- [x] grader GET  /v1/stats

PASS
```

The MoE and grader images are built and started by the CI job `images`, without a language model. The full stack of `docker-compose.real.yml` has not been run with a model yet.

## 2026-12-09 (M0 preparation, all services are mocks)

```
# Smoke test 2026-12-09 12:10 (schema check: on)
- [x] rag    GET  /health
- [x] rag    POST /v1/chat
- [x] rag    POST /v1/retrieve
- [x] moe    GET  /health
- [x] moe    POST /v1/chat
- [x] moe    POST /v1/exercises
- [x] grader GET  /health
- [x] grader POST /v1/grade
- [x] grader POST /v1/verify
- [x] grader GET  /v1/stats

PASS
```
