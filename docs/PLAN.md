# NLProf — Project Plan

**Adaptive learning system for the NLP course: classical RAG vs. task-routed Mixture of Experts**

| | |
|---|---|
| Version | 1.0 (29 Nov 2026) |
| Team | Nour, Massa, Cylia, Abderraouf, Randa |
| Hard deadline | **Saturday 2 January 2027, 23:59** (Google Classroom, no late submission) |
| Internal freeze | **Thursday 31 December 2026, 23:59** (one full day of buffer) |
| Grading weights | Paper 40% · Code + notebooks 10% · Demo + Q&A 50% (individual marks) |
| Resource index | `docs/knowledge-graph/INDEX.md` (every Drive resource, grouped by topic) |

---

## 1. Scope and objectives

We build one tutoring system and implement its "brain" two ways so we can compare them in the paper:

- **Approach A — classical RAG.** Course material is chunked, embedded and indexed. A user request retrieves relevant chunks, and one instruction-tuned open model writes the answer with citations.
- **Approach B — MoE with task-level routers.** A lightweight router classifies each request into a task (summarise, explain, generate exercise, grade) and sends it to a dedicated expert: a LoRA adapter on a shared open base model, fine-tuned for that task. Experts may also call the retrieval service for grounding.

Both approaches expose **the same API contract** (section 5), so the front-end, the grader and the evaluation harness work with either one without changes. The evaluation then answers: *which approach gives better accuracy, grading consistency and helpfulness, at what cost?*

**In scope (MVP):** chatbot with LaTeX + code rendering, lecture summaries, concept/maths explanations, exercise and quiz generator with 3 difficulty levels, submission evaluator (theory + Python code), basic instructor dashboard, verification layer, plagiarism check, evaluation against instructor answers.

**Out of scope:** user accounts and authentication beyond a demo login, cloud production deployment, a real multi-week pilot with students (we run a small simulated pilot instead), models above ~8B parameters.

**Light-load principle.** Each person's work is sized at roughly 4 to 6 hours per week. Every task below is atomic (one sitting, one clear output) and has a Definition of Done.

---

## 2. Standards followed

| Area | Standard / practice | Where it appears |
|---|---|---|
| Scope decomposition | PMI *Practice Standard for WBS* (100% rule, deliverable-oriented, work packages ≤ 1 week) | §4 |
| Schedule control | PMBOK 7 milestone schedule with phase gates | §3 |
| Responsibility | RACI matrix (one Accountable per deliverable) | §6 |
| Interfaces | OpenAPI 3.1 contracts, JSON Schema for datasets, contract-first design | §5, `contracts/` |
| Architecture | Microservices: one owner per service, communication only through contracts, mocks for anything not yet built | §5 |
| Risk | ISO 31000-style risk register (likelihood × impact, owner, response) | §8 |
| Code | PEP 8 + `ruff`, Conventional Commits, one branch per person, PR to `main` with 1 reviewer | §9 |
| Security | OWASP Top 10 for LLM Applications (prompt injection, insecure output handling), sandboxed code execution | WBS 6 |
| ML reporting | Model cards + dataset cards (Hugging Face format), fixed seeds, reported compute | WBS 2, 3 |
| Meetings | Course "Meetings Log Sheet" template: attendance, agenda, discussion, decisions, task assignments | §7 |

---

## 3. Milestones (phase gates)

Today is Sunday 29 Nov 2026. Five working weeks remain.

| ID | Gate | Date | Exit criteria |
|---|---|---|---|
| **M0** | Kick-off and contracts frozen | **Thu 3 Dec** | Repo + branches live, `contracts/` v1 merged, every service has a stub that returns mock data, seed dataset (20 Q&A items) merged |
| **M1** | Data ready | **Thu 10 Dec** | Course corpus chunked and indexed, Q&A dataset v1 (≥ 300 items) and rubric set merged, expert training sets ready |
| **M2** | Both approaches end-to-end | **Sat 19 Dec** | `/v1/chat` works for RAG and MoE, grader returns scores, front-end talks to the real services |
| **M3** | Evaluated and hardened | **Sat 26 Dec** | Evaluation harness run on both approaches, safety layer on, results tables and figures in repo |
| **M4** | Paper complete | **Tue 29 Dec** | All paper sections written, numbers final, notebook cleaned |
| **M5** | Freeze and submit | **Thu 31 Dec** (submit by Fri 1 Jan) | Archive built and checked, submitted on Classroom; deadline is Sat 2 Jan 23:59 |
| **M6** | Demo ready | date announced by the instructor | Scripted 10-minute demo rehearsed twice, every member can explain every service |

Holiday note: 24–25 Dec and 31 Dec–1 Jan are kept light. Nothing critical is scheduled on those days except the freeze.

---

## 4. Work Breakdown Structure

Each service is one work package family with one owner. Task IDs are `<WBS>.<n>`. Dates are due dates (end of day).

### WBS 1 — Project management and integration · Owner: Nour

| ID | Task | Due | Definition of Done |
|---|---|---|---|
| 1.1 | Create repo skeleton, branches, CI (`ruff` + `pytest`) | Mon 30 Nov | CI green on `main` |
| 1.2 | Write `contracts/openapi.yaml` v1 and `contracts/schemas/*.json` from §5 | Wed 2 Dec | Reviewed by every owner, merged (M0) |
| 1.3 | `docker-compose.yml` that starts every service (mocks allowed) | Thu 3 Dec | `docker compose up` runs everything locally |
| 1.4 | Weekly integration check: merge PRs, run smoke test | every Sat | Smoke test log in `docs/integration.md` |
| 1.5 | Final archive (code + paper PDF), submission | Thu 31 Dec | Archive opened and checked on a clean machine |

### WBS 2 — MoE approach: router + experts · Owner: Nour

| ID | Task | Due | Definition of Done |
|---|---|---|---|
| 2.1 | Pick base model (e.g. Qwen2.5-3B-Instruct, 4-bit) that fits a free Colab/Kaggle T4; note VRAM and tokens/s | Fri 4 Dec | `services/moe/MODEL_CHOICE.md` |
| 2.2 | Build expert training sets (summarise, explain, exercise-gen, grade) from the seed data + synthetic generation from slides | Thu 10 Dec | 4 JSONL files, ≥ 200 examples each, dataset card |
| 2.3 | Router v1: embedding + logistic-regression task classifier (4 classes + "general") | Sat 12 Dec | ≥ 90% accuracy on held-out 100 requests, confusion matrix saved |
| 2.4 | QLoRA fine-tune experts 1–2 (explainer, summariser) | Tue 15 Dec | Adapters on HF Hub (private) + loss curves |
| 2.5 | QLoRA fine-tune experts 3–4 (exercise generator, grader-feedback) | Thu 17 Dec | Adapters on HF Hub + loss curves |
| 2.6 | `services/moe` implements `/v1/chat`: router → adapter swap → answer; optional call to `/v1/retrieve` | Sat 19 Dec | Passes contract tests (M2) |
| 2.7 | Ablation: router vs. oracle routing vs. single adapter | Tue 22 Dec | Table in `results/moe_ablation.md` |
| 2.8 | Paper: "Approach B" method section + model card | Mon 28 Dec | Section in `paper/` |

### WBS 3 — RAG approach: ingestion + retrieval + generation · Owner: Massa

| ID | Task | Due | Definition of Done |
|---|---|---|---|
| 3.1 | Download course PDFs from Drive (use `docs/knowledge-graph/INDEX.md`); skip "low relevance" items | Thu 3 Dec | `data/raw/` manifest with file → Drive link |
| 3.2 | PDF → text with page numbers (PyMuPDF), LaTeX-friendly cleanup | Sat 5 Dec | `data/corpus/*.jsonl` per contract schema `chunk.json` |
| 3.3 | Chunking (≈ 500 tokens, 50 overlap) with metadata (source, chapter, page, topic id) | Mon 7 Dec | Chunk stats printed in notebook |
| 3.4 | Embeddings (e.g. `BAAI/bge-m3`, handles French + English) + FAISS index | Thu 10 Dec | `/v1/retrieve` returns top-k with scores (M1) |
| 3.5 | Retrieval eval: recall@5 / MRR on 50 hand-labelled questions | Sat 12 Dec | `results/retrieval.md` |
| 3.6 | RAG chain: prompt template with citations, same base model as MoE | Wed 16 Dec | Answers cite `[source p.N]` |
| 3.7 | `services/rag` implements `/v1/chat` (task field used only to pick the prompt template) | Sat 19 Dec | Passes contract tests (M2) |
| 3.8 | Optional improvement: re-ranker (`bge-reranker`) or hybrid BM25 | Tue 22 Dec | Before/after numbers |
| 3.9 | Paper: "Approach A" method section | Mon 28 Dec | Section in `paper/` |

### WBS 4 — Assessment service: grader + plagiarism · Owner: Cylia

| ID | Task | Due | Definition of Done |
|---|---|---|---|
| 4.1 | Rubric format (JSON Schema `rubric.json`): criteria, points, expected elements, code tests | Wed 2 Dec | Merged in `contracts/` (M0) |
| 4.2 | Python code runner in a sandbox (subprocess + timeout + memory limit, no network, inside Docker) | Tue 8 Dec | Runs `HW1`-style code; malicious sample is blocked |
| 4.3 | Unit-test based code scoring (hidden tests per exercise) | Sat 12 Dec | Score + failing-test report |
| 4.4 | Theory scoring: LLM-as-judge against the rubric, with reference answer, temperature 0, JSON output | Wed 16 Dec | Per-criterion scores + feedback in Markdown |
| 4.5 | Plagiarism check: code (AST/token similarity, e.g. `copydetect`) + text (embedding cosine vs. past submissions and course text) | Fri 18 Dec | Similarity flag in `/v1/grade` output |
| 4.6 | `services/grader` implements `/v1/grade` | Sat 19 Dec | Contract tests pass (M2) |
| 4.7 | Paper: "Automated assessment" section | Mon 28 Dec | Section in `paper/` |

### WBS 5 — Data, Q&A dataset and evaluation harness · Owner: Abderraouf

| ID | Task | Due | Definition of Done |
|---|---|---|---|
| 5.1 | Seed set: 20 Q&A items in `qa_item.json` format (5 theory, 5 maths derivation, 5 code debugging, 5 code output prediction) | Thu 3 Dec | Merged (M0); unblocks everyone |
| 5.2 | Extract questions + official answers from exams with answers (midterm, final, quiz) | Tue 8 Dec | ≥ 150 items with topic id and difficulty |
| 5.3 | Add items from tutorial sheet, HW1, external exams (CS224N, CS388, MIT 100-question set) | Thu 10 Dec | Dataset v1 ≥ 300 items + dataset card (M1) |
| 5.4 | Split train / dev / test (test set frozen, never used for training) | Thu 10 Dec | `data/qa/{train,dev,test}.jsonl` |
| 5.5 | Build 30 "student submissions" (good / partial / wrong / copied) with instructor-style grades | Mon 14 Dec | Used for grading-consistency eval |
| 5.6 | Evaluation harness: calls `/v1/chat` and `/v1/grade` on the test set; metrics: answer accuracy (LLM-judge + exact where possible), citation faithfulness, latency, cost; grading agreement (Pearson, QWK, MAE vs. instructor grades) | Sat 19 Dec | `eval/run.py --system rag|moe` |
| 5.7 | Run harness on both approaches, produce tables and plots | Wed 23 Dec | `results/` + figures (M3) |
| 5.8 | Paper: "Dataset" and "Evaluation" sections | Mon 28 Dec | Sections in `paper/` |

### WBS 6 — Safety and trust layer · Owner: Cylia (verification) with Abderraouf (test cases)

| ID | Task | Due | Owner | Definition of Done |
|---|---|---|---|---|
| 6.1 | `/v1/verify`: static checks on generated code (`bandit`, `ruff`), banned patterns (`eval`, `os.system`, network) | Tue 22 Dec | Cylia | Issues list returned |
| 6.2 | Answer guard: refuse off-course requests, flag answers that disagree with the rubric key | Wed 23 Dec | Cylia | Unit tests pass |
| 6.3 | 20 red-team prompts (prompt injection, "give me the exam answers", unsafe code) | Sat 19 Dec | Abderraouf | `eval/redteam.jsonl` + pass rate in results |

### WBS 7 — Front-end and instructor dashboard · Owner: Randa

| ID | Task | Due | Definition of Done |
|---|---|---|---|
| 7.1 | Streamlit (or Gradio) app skeleton reading `NLPROF_API_URL`; works against mock server | Sat 5 Dec | Runs with `streamlit run` |
| 7.2 | Chat page: Markdown + LaTeX (`$...$`, `$$...$$`) + code blocks with highlighting, shows sources | Thu 10 Dec | Screenshot in PR |
| 7.3 | Toggle "Approach: RAG / MoE" (switches base URL) and shows which expert answered | Sat 12 Dec | Visible in UI |
| 7.4 | Quiz/exercise page: choose topic + difficulty → call `/v1/exercises` → answer → submit to `/v1/grade` | Thu 17 Dec | Full loop on mock data |
| 7.5 | Instructor dashboard: per-topic scores, common mistakes, plagiarism flags, CSV export | Sun 20 Dec | Reads `/v1/stats` |
| 7.6 | Demo script + screenshots for paper | Sat 26 Dec | `docs/demo_script.md` |
| 7.7 | Paper: assemble template, intro, related work (use `2403.18105` LLMs for Education survey), conclusion; consistency pass | Tue 29 Dec | Full PDF compiles (M4) |
| 7.8 | Simulated pilot: 5 classmates use the demo for 20 min, then a short quiz (from the test set) and a helpfulness form (Likert 1–5) | Sat 26 Dec | Anonymised results in `results/pilot.md` |
| 7.9 | Meeting minutes for each weekly meeting (rotate note-taker if preferred) | every Sun | `docs/meetings/YYYY-MM-DD.md` |

---

## 5. Architecture and interface contracts

```
                 ┌──────────────── Front-end (Streamlit) ────────────────┐
                 │ chat · exercises · submit · instructor dashboard       │
                 └───────────────┬───────────────────────────┬───────────┘
                                 │ /v1/chat, /v1/exercises   │ /v1/grade, /v1/stats
            ┌────────────────────┴───────────┐        ┌──────┴────────────┐
            │ tutor-brain (swappable)         │        │ grader service     │
            │  A: services/rag                │        │  code sandbox      │
            │  B: services/moe (router+LoRA)  │        │  rubric LLM-judge  │
            └───────┬───────────────┬─────────┘        │  plagiarism        │
                    │ /v1/retrieve  │ /v1/verify       └──────┬────────────┘
            ┌───────┴──────┐ ┌──────┴───────┐                 │ /v1/verify
            │ retrieval    │ │ safety       │◄────────────────┘
            │ (FAISS)      │ │ verification │
            └──────────────┘ └──────────────┘
   eval harness ──► calls the same public endpoints on A and B
```

**Rule:** services talk only through these endpoints. Until a dependency is ready, call the mock server (`contracts/mock_server.py`, generated from the OpenAPI file). This is what lets everyone work in parallel from day one.

| Endpoint | Owner | Request (main fields) | Response (main fields) |
|---|---|---|---|
| `POST /v1/chat` | Massa (RAG), Nour (MoE) | `message`, `history[]`, `task?` (`summarize`/`explain`/`exercise`/`feedback`/`general`), `level?` (`beginner`/`intermediate`/`advanced`) | `answer_md` (Markdown + LaTeX), `sources[]` (`doc`, `page`, `score`), `task`, `expert`, `latency_ms` |
| `POST /v1/retrieve` | Massa | `query`, `k`, `filters?` (topic ids) | `chunks[]` (`text`, `source`, `page`, `topic`, `score`) |
| `POST /v1/exercises` | Nour (via MoE expert; RAG gives a prompt-only fallback) | `topic`, `difficulty` (1–3), `type` (`mcq`/`theory`/`code`), `n` | `items[]` in `qa_item.json` format, each with a rubric |
| `POST /v1/grade` | Cylia | `item_id` or inline `item`, `answer_text?`, `answer_code?`, `student_id` | `score`, `max_score`, `criteria[]`, `feedback_md`, `plagiarism` (`flag`, `similarity`, `match`) |
| `POST /v1/verify` | Cylia | `content`, `kind` (`code`/`answer`) | `ok`, `issues[]` (`rule`, `severity`, `line?`) |
| `GET /v1/stats` | Cylia | `course_id?` | per-topic averages, top mistakes, flags |

**Data schemas (JSON Schema in `contracts/schemas/`):**

- `chunk.json`: `id`, `text`, `source`, `page`, `chapter`, `topic_ids[]`
- `qa_item.json`: `id`, `type` (`theory`/`derivation`/`code_debug`/`code_output`/`mcq`), `topic_ids[]`, `difficulty` (1–3), `question_md`, `reference_answer_md`, `code?`, `tests?`, `rubric_id`, `source`
- `rubric.json`: `id`, `criteria[]` (`name`, `points`, `expected`, `type`: `concept`/`maths`/`code_test`)

Changing a contract after M0 needs a PR approved by every owner who consumes it.

---

## 6. RACI matrix

R = Responsible (does it) · A = Accountable (signs off) · C = Consulted · I = Informed

| Deliverable | Nour | Massa | Cylia | Abderraouf | Randa |
|---|---|---|---|---|---|
| Repo, CI, contracts, integration (WBS 1) | **A/R** | C | C | C | I |
| MoE router + experts (WBS 2) | **A/R** | C | I | C | I |
| RAG pipeline + retrieval (WBS 3) | C | **A/R** | I | C | I |
| Grader + plagiarism (WBS 4) | C | I | **A/R** | C | I |
| Q&A dataset + eval harness (WBS 5) | C | C | C | **A/R** | I |
| Simulated pilot (7.8) | I | I | I | C | **A/R** |
| Safety layer (WBS 6) | I | I | **A/R** | R | I |
| Front-end + dashboard (WBS 7) | C | I | C | I | **A/R** |
| Scientific paper | C | R | R | R | **A/R** |
| Final archive + submission | **A/R** | I | I | I | C |
| Demo | R | R | R | R | **A/R** |

---

## 7. Communication and meetings

- **Weekly meeting**: every Sunday, 30 minutes, online. Agenda: (1) each owner, 2 minutes: done / next / blocked, (2) contract changes, (3) risks, (4) decisions and task assignment.
- **Minutes**: written in the course *Meetings Log Sheet* format (present/absent, agenda, discussion per item, decisions, assigned tasks) and committed to `docs/meetings/`. They go in the final archive.
- **Async**: a short message in the group chat when a task is done (`[3.4 done] retrieval endpoint live`).
- **Meeting dates**: Sun 29 Nov (kick-off), 6 Dec, 13 Dec, 20 Dec, 27 Dec. Extra 15-minute check on Wed 30 Dec before the freeze.

---

## 8. Risk register

| # | Risk | L | I | Response | Owner |
|---|---|---|---|---|---|
| R1 | Not enough free GPU for fine-tuning 4 experts | M | H | Use 4-bit QLoRA on Kaggle (30 h/week T4) + Colab; drop to 1.5B base if needed; adapters are small | Nour |
| R2 | PDF extraction breaks formulas | H | M | Keep page images for citation; accept degraded LaTeX in chunks; explanations come from the model | Massa |
| R3 | Dataset too small for reliable evaluation | M | H | Frozen test set first; add external exam sets; report confidence intervals | Abderraouf |
| R4 | Contract drift between services | M | H | Contract tests in CI; changes only by PR approved by consumers | Nour |
| R5 | LLM-judge grading inconsistent | M | M | Temperature 0, rubric-anchored prompt, 3-sample majority, compare with instructor grades | Cylia |
| R6 | Holiday availability | H | M | Critical path ends 19 Dec; 24–25 Dec and 31 Dec–1 Jan kept light | All |
| R7 | Code sandbox escape during demo | L | H | Docker, no network, CPU/memory/time limits, `bandit` pre-check | Cylia |
| R8 | Someone cannot explain the whole system at Q&A | M | H | 10-minute "teach-back" per service at the 20 Dec and 27 Dec meetings | Randa |

---

## 9. Repository and branch workflow

- Repository: `NLProf` on GitHub. Branches: `main` (protected, always runs), and one working branch per person: `nour`, `massa`, `cylia`, `abderraouf`, `randa`.
- Work on your branch, inside your own `services/<name>/` folder (plus `data/`, `eval/`, `paper/` sections you own). Open a PR to `main` when a task is done; one reviewer, CI must pass. Rebase your branch on `main` after each merge.
- Commit messages follow Conventional Commits: `feat(rag): add FAISS index`, `fix(grader): enforce timeout`.
- Large files (models, raw PDFs) do not go in Git. Models go to the Hugging Face Hub, raw data stays in Drive, the manifest links them.

```
NLProf/
├── contracts/          openapi.yaml, schemas/, mock_server.py
├── services/
│   ├── rag/            Approach A
│   ├── moe/            Approach B (router + experts)
│   ├── grader/         grading, plagiarism, safety verify
│   └── frontend/       Streamlit app + dashboard
├── data/               manifests, qa/, rubrics/ (small files only)
├── eval/               harness, red-team set
├── results/            tables, figures
├── notebooks/          explained notebooks for the submission
├── paper/              report sources
└── docs/               PLAN.md, knowledge-graph/, meetings/
```

---

## 10. Per-person summary (what you own, what you need, when)

**Nour** — MoE approach (router + 4 LoRA experts), contracts, integration, final archive. Needs: seed data (5.1, Thu 3 Dec), can generate synthetic data independently. Key dates: contracts Wed 2 Dec, router Sat 12 Dec, MoE live Sat 19 Dec.

**Massa** — RAG approach end to end: ingestion, chunking, embeddings, retrieval, generation with citations. Needs: nothing from others (corpus is in Drive). Key dates: retrieval live Thu 10 Dec, RAG live Sat 19 Dec.

**Cylia** — Grader (code sandbox, rubric judge), plagiarism check, safety verification, stats endpoint. Needs: rubric format (own), seed items (5.1). Key dates: sandbox Tue 8 Dec, grader live Sat 19 Dec, safety Wed 23 Dec.

**Abderraouf** — Q&A dataset and rubrics from exams, simulated submissions, evaluation harness, red-team set. Needs: nothing to start; harness uses mocks until M2. Key dates: seed Thu 3 Dec, dataset v1 Thu 10 Dec, results Wed 23 Dec.

**Randa** — Front-end (chat with LaTeX/code, exercises, approach toggle), instructor dashboard, simulated pilot, demo script, paper assembly, meeting minutes. Needs: mock server only. Key dates: chat page Thu 10 Dec, dashboard Sun 20 Dec, paper Tue 29 Dec.

---

## 11. Paper outline (course template) and section owners

1. Abstract, Introduction — Randa
2. Related work (LLMs in education, RAG, MoE, automated grading) — Randa, with one paragraph each from Massa, Nour, Cylia
3. Dataset — Abderraouf
4. System architecture — Nour
5. Approach A: RAG — Massa
6. Approach B: Task-routed MoE — Nour
7. Automated assessment and safety — Cylia
8. Evaluation: setup, results, RAG vs. MoE comparison, pilot — Abderraouf
9. Discussion, limitations, ethics — Cylia
10. Conclusion — Randa

Draft text in Markdown under `paper/sections/`, then assembled into the template on Tue 29 Dec.
