# NLProf

Adaptive learning system for the NLP course. Two interchangeable "tutor brains" are built and compared:

- **A: classical RAG** (`services/rag`)
- **B: Mixture of Experts with task-level routing** (`services/moe`)

Both implement the same API (`contracts/openapi.yaml`), so the front-end, grader and evaluation harness work with either.

- Plan, milestones, WBS, RACI: [`docs/PLAN.md`](docs/PLAN.md)
- Index of every course resource (Drive): [`docs/knowledge-graph/INDEX.md`](docs/knowledge-graph/INDEX.md)

Branches: `main` (protected) plus one per member: `nour`, `massa`, `cylia`, `abderraouf`, `randa`. Work on your branch, open a PR to `main`.

Deadline: Saturday 2 January 2027, 23:59. Internal freeze: Thursday 31 December 2026.
