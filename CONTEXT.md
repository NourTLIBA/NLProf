# NLProf: state of advancement and next steps

_Last updated: Friday 1 January 2027. Update this file whenever a milestone task lands._

**Ordered steps for Nour and Randa: [`docs/NEXT_STEPS.md`](docs/NEXT_STEPS.md).**

## Where we are

| Milestone | Date | Status |
|---|---|---|
| M0 Contracts frozen | Sat 12 Dec | In use by all services. Three owner reviews are still missing in `contracts/CHANGELOG.md`. |
| M1 Data ready | Thu 17 Dec | Done: dataset v1 (387 items), 45 quiz questions, four expert training sets. |
| M2 Both approaches end to end | Tue 22 Dec | RAG and grader are on `main`. MoE service and website work and are on `nour`. |
| M3 Evaluated and hardened | Sun 27 Dec | Test done on Kaggle with version 2b5fca8 (1 January): RAG 49 and MoE 48 of 68 by the automatic grader, no winner (`results/final/test.md`). First RAG run on 26 December: 35 of 68. Dev: RAG 41 and MoE 39 of 55 (`results/final/dev.md`). Safety, 15 common prompts by reading: RAG 14, MoE 10. Open: marking by the team. |
| M4 Paper complete | Tue 29 Dec | All parts drafted in `paper/sections/`. Open: course template, check by each owner. |
| M5, M6 | 31 Dec, demo | Demo script and archive tool ready. |

## What exists now

### Shared infrastructure (Nour, WBS 1)

- **CI** (`.github/workflows/ci.yml`): on every push to a team branch and every PR to `main`, runs `ruff check`, `ruff format --check`, `pytest`, then builds the stack with `docker compose` and runs the smoke test.
- **Contract v1** (`contracts/openapi.yaml`): all seven endpoints (`/health` plus the six `/v1/*`) now have named request and response schemas. Changes from the draft are listed in `contracts/CHANGELOG.md`, which also holds the owner review checklist (Nour ticked, four to go).
- **Contract tests** (`tests/`): the OpenAPI file and every JSON schema are checked for validity. `tests/contract.py` gives every service `response_validator(path, method, payload)` and `request_validator(...)` so owners can test their own responses against the contract.
- **Mock server** (`services/mock`): FastAPI app that answers every endpoint with canned, contract-valid data. `SERVICE=rag|moe|grader|all` mounts only that role's endpoints.
- **docker-compose.yml**: starts `rag` (port 8001), `moe` (8002) and `grader` (8003), each running the mock for now; `frontend` (8501) is behind a profile. `docker-compose.real.yml` switches the MoE and the grader to the real services; CI builds and starts both images without a model.
- **Smoke test** (`tools/smoke_test.py`): calls every endpoint of every service and validates the responses. First run logged in `docs/integration.md`: 10/10 passed against the mocks.

Checked on 9 Dec: `ruff` clean, 23 tests pass, `docker compose up --wait` brings all three services to healthy, smoke test passes.

### Approach B, MoE (Nour, WBS 2)

- **Base model (2.1)**: `Qwen/Qwen3-4B-Instruct-2507` in 4-bit NF4 with fp16 compute, shared with the RAG approach. Reasons, alternatives (Qwen3.5-4B, Gemma 4 E4B, Qwen2.5-3B as fallback, Phi-4-mini) and estimated memory are in `services/moe/MODEL_CHOICE.md`. Measured on a T4 with `services/moe/bench/bench_model.py`.
- **Expert and router sets (2.2)**: `services/moe/data_prep/build_expert_sets.py` turns Q&A items, course chunks and graded submissions into four chat-format training sets (explainer, summariser, exercise, feedback) and a labelled router set, and never uses test-split items. Tested. `services/moe/DATASET_CARD.md` explains how each set reaches 200 examples.

- **Router (2.3)**: version 4, 90 of 100 on requests that guided its training, 128 of 142 on requests with pasted text (version 2: 92). `notebooks/MOE02_Test_Run.ipynb` runs the MoE on the evaluation questions with the router in charge (`--task auto`). A new test set is needed.
- **Experts (2.4, 2.5)**: the four 4B experts were trained on a Colab T4 (`results/moe_4b/`, adapters in the school Drive). In a first check the feedback and explainer experts gave wrong results, so the service uses only `summariser` and `exercise` and the untrained base model answers for those two (decided on 31 December, set in `services/moe/model.py`). Light 0.6B versions were trained on a laptop to test the whole chain (`results/moe_small/`, `results/moe_answers.md`).
- **Service (2.6)**: loads a base model and one adapter per expert, answers `/v1/chat` and `/v1/exercises`.

### Website (Randa, WBS 7)

- `services/frontend`: home, chat (one tutor or both side by side), exercises, quiz and dashboard, 41 tests. Settings and limits in its README.

### Other members (on `main`)

- **Massa**: RAG service, three notebooks, evaluation runs in `results/`.
- **Cylia**: grader, sandbox, plagiarism check, `/v1/verify`, answer guard. Theory answers need a judge model, code answers need Docker.
- **Abderraouf**: dataset v1, rubrics, split, 30 simulated submissions, 20 red-team prompts, evaluation harness.

## Needs a person

- 100 new router requests, 20 from each member (N9b).
- Check 10% of the lecture summaries (24 of 233).
- Pilot with classmates (R15), meeting minutes (R20), submission (N26).
