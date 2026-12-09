# services/mock

A tiny FastAPI server that implements every endpoint of `contracts/openapi.yaml` v1 with canned data. Owner: Nour (task 1.3).

It lets everyone work before the real services exist: the front-end, the grader and the evaluation harness call the mock, and switch to the real service by changing a URL.

```bash
pip install -r services/mock/requirements.txt
cd services/mock
SERVICE=all uvicorn app:app --port 8000      # or SERVICE=rag | moe | grader
```

`SERVICE` mounts only the endpoints that role owns (`rag`: chat, retrieve; `moe`: chat, exercises; `grader`: grade, verify, stats). `/health` is always there.

Tests in `tests/test_mock_contract.py` check every mock response against the contract, so the mock is also the reference example of a valid response.

When your real service is ready, point its block in `docker-compose.yml` at your own `services/<name>/Dockerfile` instead of this folder.
