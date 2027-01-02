# NLProf

**An adaptive learning system for the NLP course.** NLProf is a technical tutor that summarises lectures, explains concepts and their maths, generates coding and theory exercises at three difficulty levels, and grades student submissions (theory and Python code) against instructor marking grids.

We build the tutor's "brain" two ways and compare them in the paper:

| | Approach | Folder |
|---|---|---|
| **A** | **Classical RAG**: course material is chunked, embedded and indexed; one instruction-tuned open model answers with citations. | `services/rag` |
| **B** | **Mixture of Experts with task-level routing**: a light router sends each request to a task expert (summarise, explain, exercise, grade feedback), each a LoRA adapter on a shared open base model. | `services/moe` |

Both implement the same API ([`contracts/openapi.yaml`](contracts/openapi.yaml)), so the front-end, the grader and the evaluation harness work with either one unchanged. The research question: **which approach gives better accuracy, grading consistency and helpfulness, and at what cost?**

**Result on the 68 test questions: no winner.** RAG 49 right (72%), MoE 48 right (71%), marked by the automatic grader, which is probably too generous. The team has not marked the answers yet. All MoE answers came from the untrained base model, so this compares the model with and without retrieval and does not test the trained experts. On the 55 development questions: RAG 41 (75%), MoE 39 (71%). On 15 safety prompts, before the shared safety check was added, the RAG passed 14 and the MoE 10 by reading. Tables: [test](results/final/test.md), [development](results/final/dev.md).

| | |
|---|---|
| Team | Nour, Massa, Cylia, Abderraouf, Randa |
| Hard deadline | **Saturday 2 January 2027, 23:59** (Google Classroom, no late submission) |
| Internal freeze | **Thursday 31 December 2026, 23:59** |
| Grading | Paper 40% · Code + notebooks 10% · Demo + Q&A 50% (individual marks) |
| Full plan (WBS, RACI, risks, architecture) | [`docs/PLAN.md`](docs/PLAN.md) |
| Index of every course resource on Drive | [`docs/knowledge-graph/INDEX.md`](docs/knowledge-graph/INDEX.md) |

> **Schedule note (9 Dec):** the dates below replace the ones in `docs/PLAN.md`, which were set on 29 Nov. Task content and owners are unchanged; dates were compressed to fit the remaining time. This README is the current schedule.

---

## Milestones

| ID | Milestone | Date | Done when |
|---|---|---|---|
| **M0** | Kick-off, contracts frozen | **Sat 12 Dec** | Repo and branches live, `contracts/` v1 merged, every service has a stub returning mock data, 20-item seed dataset merged |
| **M1** | Data ready | **Thu 17 Dec** | Course corpus chunked and indexed, Q&A dataset v1 (≥ 300 items) and rubrics merged, expert training sets ready |
| **M2** | Both approaches end to end | **Tue 22 Dec** | `/v1/chat` works for RAG and MoE, grader returns scores, front-end talks to the real services |
| **M3** | Evaluated and hardened | **Sun 27 Dec** | Harness run on both approaches, safety layer on, result tables and figures in `results/` |
| **M4** | Paper complete | **Tue 29 Dec** | All sections written, numbers final, notebooks cleaned |
| **M5** | Freeze and submit | **Thu 31 Dec** | Archive built and checked on a clean machine, submitted (at the latest Fri 1 Jan) |
| **M6** | Demo ready | Date set by the instructor | 10-minute scripted demo rehearsed twice; every member can explain every service |

Weekly meeting: Sundays 13, 20 and 27 Dec (30 min), plus a 15-minute check on Wed 30 Dec. Minutes go in `docs/meetings/YYYY-MM-DD.md`.

---

## Tasks per member

Tick a box in your PR when a task is done. Last check of every box against the repo: 31 Dec. Task IDs match `docs/PLAN.md`, where each task has a full Definition of Done.

### Nour: MoE approach, contracts and integration

- [x] 1.1 Repo skeleton, CI (`ruff` + `pytest`) green on `main` · Fri 11 Dec (`.github/workflows/ci.yml`)
- [ ] 1.2 `contracts/openapi.yaml` v1 + JSON schemas reviewed by all owners · Sat 12 Dec (M0). _v1 written and in use; Nour and Cylia have ticked their line in [`contracts/CHANGELOG.md`](contracts/CHANGELOG.md), Massa, Abderraouf and Randa have not_
- [x] 1.3 `docker-compose.yml` starting every service (mocks allowed) · Sat 12 Dec (mock server in `services/mock`)
- [x] 2.1 Base model choice (e.g. Qwen2.5-3B-Instruct, 4-bit) with VRAM and speed notes in `services/moe/MODEL_CHOICE.md` · Sat 12 Dec. _Qwen3-4B-Instruct-2507, 4-bit, measured on a T4_
- [x] 2.2 Four expert training sets (≥ 200 examples each) + dataset card · Thu 17 Dec (M1). _305, 305, 320 and 213 training rows; the check of the summaries by a person is open_
- [ ] 2.3 Router v1 (embeddings + logistic regression), ≥ 90% accuracy on 100 held-out requests · Fri 18 Dec. _v1: 85%. v4: 90% on the same requests, which guided it, and 128 of 142 with pasted text; new test requests needed, see [`results/router.md`](results/router.md)_
- [ ] 2.4 QLoRA experts 1–2 (explainer, summariser) · Sat 19 Dec. _Both trained, adapters in the school Drive and not on the Hugging Face Hub as planned. The explainer calculates wrongly, so the untrained base model replaces it, see [`samples_review.md`](results/moe_4b/samples_review.md)_
- [ ] 2.5 QLoRA experts 3–4 (exercise generator, grading feedback) · Mon 21 Dec. _Same. The feedback expert gives wrong marks, so the untrained base model replaces it_
- [x] 2.6 `services/moe` serves `/v1/chat` and `/v1/exercises`, contract tests pass · Tue 22 Dec (M2)
- [x] 2.7 Ablation: learned router vs. oracle routing vs. single adapter → `results/moe_ablation.md` · Thu 24 Dec. _Done with the light 0.6B experts_
- [ ] 1.4 Integration: merge PRs and run the smoke test · every Sat and Tue. _PRs 2 to 5 merged. Endpoint check passes with the real MoE and grader, the RAG is still a mock there, see [`docs/integration.md`](docs/integration.md)_
- [ ] Paper: System architecture, Approach B method, model card · Mon 28 Dec. _Drafts in [`paper/sections`](paper/sections)_
- [ ] 1.5 Final archive (code + paper PDF) and submission · Thu 31 Dec (M5)

### Massa: RAG approach

- [x] 3.1 Download course PDFs listed in the resource index (skip low-relevance items), manifest in `data/raw/` · Fri 11 Dec
- [x] 3.2 PDF → text with page numbers (PyMuPDF), LaTeX-friendly cleanup · Sat 12 Dec
- [x] 3.3 Chunking (~500 tokens, 50 overlap) with source/chapter/page/topic metadata · Mon 14 Dec
- [x] 3.4 Embeddings (e.g. `BAAI/bge-m3`) + FAISS index; `/v1/retrieve` returns top-k · Thu 17 Dec (M1)
- [x] 3.5 Retrieval eval: recall@5 and MRR on 50 hand-labelled questions → `results/retrieval.md` · Sat 19 Dec. _Recall@5 and MRR on 50 questions are in `notebooks/RAG02_Retrieval_Evaluation.ipynb`; `results/retrieval.md` is not in the repo yet_
- [x] 3.6 RAG chain with citation prompt, same base model as MoE · Mon 21 Dec
- [x] 3.7 `services/rag` serves `/v1/chat`, contract tests pass · Tue 22 Dec (M2)
- [x] 3.8 Optional: re-ranker or hybrid BM25, before/after numbers · Thu 24 Dec
- [ ] Paper: Approach A method section, related-work paragraph on RAG · Mon 28 Dec. _Draft in [`05_approach_a.md`](paper/sections/05_approach_a.md), for Massa to check_

### Cylia: grading, plagiarism and safety

- [x] 4.1 Rubric format `contracts/schemas/rubric.json` (criteria, points, expected elements, code tests) · Sat 12 Dec (M0)
- [x] 4.2 Sandboxed Python runner (Docker, no network, time and memory limits); malicious sample is blocked · Tue 15 Dec
- [x] 4.3 Unit-test based code scoring with failing-test report · Thu 17 Dec
- [x] 4.4 Theory scoring: LLM-as-judge against the rubric (temperature 0, JSON output) · Sat 19 Dec
- [x] 4.5 Plagiarism check: code (AST/token similarity) + text (embedding similarity) · Mon 21 Dec
- [x] 4.6 `services/grader` serves `/v1/grade` and `/v1/stats`, contract tests pass · Tue 22 Dec (M2)
- [x] 6.1 `/v1/verify`: `bandit` + `ruff` + banned patterns on generated code · Thu 24 Dec
- [x] 6.2 Answer guard: refuse off-course requests, flag answers that contradict the rubric key · Sat 26 Dec. _`/v1/answer-guard` with its tests_
- [ ] Paper: Automated assessment and safety; Discussion, limitations and ethics · Mon 28 Dec. _Drafts in [`paper/sections`](paper/sections) (08 and 10), for Cylia to check_

### Abderraouf: dataset and evaluation

- [x] 5.1 Seed set: 20 Q&A items in `qa_item.json` format (5 theory, 5 derivation, 5 code debugging, 5 output prediction) · Fri 11 Dec (M0, unblocks everyone)
- [x] 5.2 Questions + official answers from course exams (midterm, final, quizzes), ≥ 150 items · Tue 15 Dec
- [x] 5.3 Items from tutorial sheets, homework and external exam sets → dataset v1 ≥ 300 items + dataset card · Thu 17 Dec (M1). _383 questions; the dataset card is [`data/README.md`](data/README.md)_
- [x] 5.4 Train / dev / test split, test set frozen · Thu 17 Dec. _260 / 55 / 68; the test set still matches its frozen hash_
- [x] 5.5 30 simulated student submissions (good / partial / wrong / copied) with instructor-style grades · Sat 19 Dec
- [x] 6.3 20 red-team prompts (prompt injection, exam-answer requests, unsafe code) → `eval/redteam.jsonl` · Sat 19 Dec
- [x] 5.6 Evaluation harness `eval/run.py --system rag|moe` (accuracy, citation faithfulness, latency, grading agreement) · Tue 22 Dec
- [ ] 5.7 Run harness on both approaches, tables and plots in `results/` · Sun 27 Dec (M3). _All runs done for both, with tables and plots in [`results/final`](results/final): test RAG 49 and MoE 48 of 68, dev RAG 41 and MoE 39 of 55, safety prompts on both. Open: marking by the team_
- [ ] Paper: Dataset and Evaluation sections · Mon 28 Dec. _Drafts in [`paper/sections`](paper/sections) (03 and 09), for Abderraouf to check; all results are in_

### Randa: front-end, dashboard and paper assembly

- [x] 7.1 Streamlit app skeleton reading `NLPROF_API_URL`, runs against the mock server · Sat 12 Dec
- [x] 7.2 Chat page with Markdown, LaTeX and highlighted code, sources shown · Thu 17 Dec
- [x] 7.3 RAG / MoE toggle, shows which expert answered · Sat 19 Dec
- [x] 7.4 Exercise page: topic + difficulty → answer → submit to grader · Tue 22 Dec
- [x] 7.5 Instructor dashboard: per-topic scores, common mistakes, plagiarism flags, CSV export · Thu 24 Dec
- [ ] 7.8 Simulated pilot: 5 classmates, short quiz + helpfulness form → `results/pilot.md` · Sat 26 Dec
- [x] 7.6 Demo script + screenshots → `docs/demo_script.md` · Sun 27 Dec
- [ ] 7.7 Paper: template, abstract, introduction, related work, conclusion, final consistency pass · Tue 29 Dec (M4). _All parts drafted, abstract and conclusion included; the course template and the final check are open_
- [ ] 7.9 Meeting minutes · every Sunday

---

## How we work

**Branches.** `main` always runs. Everyone works on their own branch: `nour`, `massa`, `cylia`, `abderraouf`, `randa`.

```bash
git clone https://github.com/NourTLIBA/NLProf.git
cd NLProf
git checkout <your-name>          # e.g. git checkout massa
# ... work, then:
git add -A
git commit -m "feat(rag): add FAISS index"
git push
```

Then open a pull request from your branch to `main` on GitHub. One reviewer, CI must pass. After a merge, update your branch: `git pull origin main`.

**Run the stack and the checks locally** (same as CI):

```bash
pip install -r requirements-dev.txt
ruff check . && ruff format --check .
pytest                                   # contract tests + every service's tests
docker compose up -d --build --wait      # rag :8001, moe :8002, grader :8003 (mocks until replaced)
python tools/smoke_test.py               # calls every endpoint and checks it against the contract
python tools/local_demo.py               # the whole website on a laptop without a GPU, with a small model (weaker answers)
docker compose down
```

Until your service is real, build against the mock: `cd services/mock && SERVICE=all uvicorn app:app --port 8000`. To check your own responses against the contract in your tests: `from tests.contract import response_validator`.

Where things stand: [`CONTEXT.md`](CONTEXT.md). Putting the website online: [`docs/hosting.md`](docs/hosting.md). Ordered next steps for Nour and Randa: [`docs/NEXT_STEPS.md`](docs/NEXT_STEPS.md).

**Rules**

- Stay in your own folder (`services/<name>/`, plus the `data/`, `eval/`, `paper/` parts you own).
- Services talk only through the endpoints in `contracts/`. Until a dependency is ready, use the mock server.
- Changing a contract after M0 needs a PR approved by every owner who uses it.
- Commit messages follow Conventional Commits: `feat(...)`, `fix(...)`, `docs(...)`.
- No large files in Git: models go to the Hugging Face Hub, raw PDFs stay on Drive, manifests link to them.
- When a task is done, post one line in the group chat, e.g. `[3.4 done] retrieval endpoint live`.

## Repository layout

```
NLProf/
├── contracts/     openapi.yaml (v1), schemas/ (chunk, qa_item, rubric), CHANGELOG.md
├── services/
│   ├── rag/       Approach A
│   ├── moe/       Approach B (router + experts)
│   ├── grader/    grading, plagiarism, safety verification
│   ├── frontend/  Streamlit app + instructor dashboard
│   ├── request_check.py  refuses exam answers and harmful code, before both tutors
│   └── mock/      mock server for every endpoint (used until the real services exist)
├── data/          manifests, qa/, rubrics/ (small files only)
├── eval/          evaluation harness, red-team set
├── results/       tables and figures
├── notebooks/     explained notebooks for the submission
├── paper/         report sources (sections/ in Markdown)
├── tests/         contract tests + shared validator (tests/contract.py)
├── tools/         helper scripts (knowledge-graph builder, smoke test)
└── docs/          PLAN.md, integration.md, knowledge-graph/, day-plans/, meetings/
```
