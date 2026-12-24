# NLProf: state of advancement and next steps

_Last updated: Wednesday 9 December 2026 (branch `nour`). Update this file whenever a milestone task lands._

## Where we are

| Milestone | Date | Status |
|---|---|---|
| M0 Kick-off, contracts frozen | Sat 12 Dec | **In progress.** Skeleton, CI, contract v1, docker-compose and mock server done on `nour`. Missing: owner reviews of the contract, the 20-item seed set (Abderraouf, 5.1), rubric format sign-off (Cylia, 4.1). |
| M1 Data ready | Thu 17 Dec | Not started, except the MoE dataset builder (ready, waiting for data). |
| M2–M6 | 22 Dec → demo | Not started. |

Note: the GitHub repository was still empty on 9 Dec. Everything below lives on the `nour` branch until it is pushed and merged into `main`.

## What exists now

### Shared infrastructure (Nour, WBS 1)

- **CI** (`.github/workflows/ci.yml`): on every push to a team branch and every PR to `main`, runs `ruff check`, `ruff format --check`, `pytest`, then builds the stack with `docker compose` and runs the smoke test.
- **Contract v1** (`contracts/openapi.yaml`): all seven endpoints (`/health` plus the six `/v1/*`) now have named request and response schemas. Changes from the draft are listed in `contracts/CHANGELOG.md`, which also holds the owner review checklist (Nour ticked, four to go).
- **Contract tests** (`tests/`): the OpenAPI file and every JSON schema are checked for validity. `tests/contract.py` gives every service `response_validator(path, method, payload)` and `request_validator(...)` so owners can test their own responses against the contract.
- **Mock server** (`services/mock`): FastAPI app that answers every endpoint with canned, contract-valid data. `SERVICE=rag|moe|grader|all` mounts only that role's endpoints.
- **docker-compose.yml**: starts `rag` (port 8001), `moe` (8002) and `grader` (8003), each running the mock for now; `frontend` (8501) is behind a profile until a Dockerfile exists. Owners swap in their own service by changing one `build.context` line.
- **Smoke test** (`tools/smoke_test.py`): calls every endpoint of every service and validates the responses. First run logged in `docs/integration.md`: 10/10 passed against the mocks.

Checked on 9 Dec: `ruff` clean, 23 tests pass, `docker compose up --wait` brings all three services to healthy, smoke test passes.

### Approach B, MoE (Nour, WBS 2)

- **Base model (2.1)**: `Qwen/Qwen3-4B-Instruct-2507` in 4-bit NF4 with fp16 compute, shared with the RAG approach. Reasons, alternatives (Qwen3.5-4B, Gemma 4 E4B, Qwen2.5-3B as fallback, Phi-4-mini) and estimated memory are in `services/moe/MODEL_CHOICE.md`. Real T4 numbers are still to measure with `services/moe/bench/bench_model.py`.
- **Expert and router sets (2.2)**: `services/moe/data_prep/build_expert_sets.py` turns Q&A items, course chunks and graded submissions into four chat-format training sets (explainer, summariser, exercise, feedback) and a labelled router set, and never uses test-split items. Tested. `services/moe/DATASET_CARD.md` explains how each set reaches 200 examples.

### Other members

Nothing merged yet. Each member's task list is in `README.md`.

## Next steps

### Before M0 (Sat 12 Dec)

1. **Push** the `nour` branch and open a PR into `main`; merge once CI is green so every branch starts from the same base (`git pull origin main` on each branch).
2. **Contract review**: Massa, Cylia, Abderraouf and Randa each read the endpoints they use and tick their line in `contracts/CHANGELOG.md`. Then the contract is frozen.
3. **Seed set (Abderraouf, 5.1)**: 20 items in `data/qa/seed.jsonl`. This unblocks the MoE builder, the grader tests and the harness.
4. **Rubric format (Cylia, 4.1)**: confirm `contracts/schemas/rubric.json` or propose changes before the freeze.
5. **Front-end skeleton (Randa, 7.1)**: point it at the mock (`http://localhost:8001` etc.).
6. **Nour, 2.1**: run `bench_model.py` on a Colab/Kaggle T4, fill in the "Measured" column of `MODEL_CHOICE.md`, tick 2.1. If peak training memory is above 14 GB, switch to the fallback model and tell Massa (same base for RAG).

### Towards M1 (Thu 17 Dec)

- Nour, 2.2: rerun the builder when the seed set and dataset v1 land; generate teacher summaries for `summariser_todo.jsonl` and synthetic graded answers for `feedback.jsonl`; reach 200 per expert.
- Nour, 2.3 (Fri 18 Dec): router v1, sentence embeddings + logistic regression on `router.jsonl`, 100 held-out requests, ≥ 90% accuracy, confusion matrix saved.
- Massa: corpus chunked (3.3) and `/v1/retrieve` live (3.4). The MoE summariser set depends on the chunks.
- Abderraouf: dataset v1 ≥ 300 items and the frozen test split (5.3, 5.4).

### Risks to watch

- **Repository not pushed yet**: nobody else can start from the shared skeleton until `nour` is on GitHub and merged.
- **GPU time**: QLoRA for four experts needs about four T4 sessions; book Colab/Kaggle time early (2.4 is Sat 19 Dec).
- **Seed data late**: 2.2, 4.3 and 5.6 all depend on 5.1; if it slips past Sat 12 Dec, use the mock item in `services/mock/fixtures.py` to keep building.
