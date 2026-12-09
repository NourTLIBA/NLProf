# Integration log (task 1.4)

Every Saturday and Tuesday: merge open PRs into `main`, then run

```bash
docker compose up -d --build --wait
python tools/smoke_test.py
docker compose down
```

and paste the output below (newest first). CI runs the same smoke test on every push.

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
