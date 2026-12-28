# NLProf: state of advancement and next steps

_Last updated: Monday 28 December 2026. Update this file whenever a milestone task lands._

**Ordered steps for Nour and Randa: [`docs/NEXT_STEPS.md`](docs/NEXT_STEPS.md).**

## Where we are

| Milestone | Date | Status |
|---|---|---|
| M0 Contracts frozen | Sat 12 Dec | Merged, but the contract is not frozen: PR 3 changes `/v1/stats`, and three owner reviews are missing. |
| M1 Data ready | Thu 17 Dec | Dataset v1 (387 items) and its split are in PR 2, not merged. The course chunks are not in the repo. Expert training sets are not built. |
| M2 Both approaches end to end | Tue 22 Dec | **Late.** RAG is on `massa`, the grader is in PR 3; the MoE service and the front-end do not exist yet. |
| M3 Evaluated and hardened | Sun 27 Dec | **Late.** The harness is in PR 2; no evaluation has been run. |
| M4 Paper complete | Tue 29 Dec | No section written yet. |
| M5, M6 | 31 Dec, demo | Not started. |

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

### Other members (on their branches, not on `main`)

- **Massa**: RAG service (`services/rag`) and three notebooks on `massa`. No pull request yet.
- **Cylia**: grader, sandbox, plagiarism check, `/v1/verify` and answer guard in PR 3.
- **Abderraouf**: dataset v1, rubrics, split, 30 simulated submissions, 20 red-team prompts and the evaluation harness in PR 2. CI is red on lint.
- **Randa**: no commits yet.

Merge order without conflicts: PR 2, PR 3, then `massa`.
