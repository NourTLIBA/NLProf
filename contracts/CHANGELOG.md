# Contract changelog

## Dashboard data (31 Dec 2026, no change to the contract)

`/v1/stats` keeps only the submission counts of v1.0.0. Scores per topic, common mistakes and plagiarism flags come from the website, which records every `GradeResponse` it receives in its own gradebook (`services/frontend/gradebook.py`). It stores the marks, not the answers. Marks given by another client of the grader do not appear on the dashboard. This settles step N4 of `docs/NEXT_STEPS.md`; Cylia and Randa can still ask for another solution.

## v1.0.0 (9 Dec 2026, frozen at M0 once every owner has ticked the review below)

Changes from draft v0.1:

- Added `GET /health` on every service (used by `docker compose` and the smoke test).
- Every inline request/response body now has a named schema in `components` (`RetrieveRequest`, `RetrieveResponse`, `ExercisesRequest`, `ExercisesResponse`, `VerifyRequest`, `VerifyResponse`, `StatsResponse`, `Source`, `Criterion`, `Message`).
- `ChatResponse.task` is now an enum (same values as `ChatRequest.task`).
- `RetrieveResponse.chunks[]` carries a `score`.
- `GradeResponse` fields are now required, `plagiarism.flag` is required.
- `VerifyResponse.issues[]` gains an optional `message`.
- `StatsResponse` is aligned to Grader's repository-backed submission statistics (`total_submissions`, `by_modality`, `unique_students`, `unique_scopes`, `latest_submission_at`, `persistence`).
- Added `POST /v1/answer-guard` (`AnswerGuardRequest`, `AnswerGuardIssue`, `AnswerGuardResponse`) for standalone off-course scope and reference-consistency checks; preserved optional Answer Guard context fields on `VerifyRequest` when `kind` is `answer`.
- `GradeRequest` gains optional inline `rubric` (`schemas/rubric.json`) and explicit `allOf` / `minLength` requirements; `GradeResponse` requires `criteria[].comment` and `plagiarism.similarity`.
- Added structured `ErrorResponse` (`error.code`, `error.message`) and standard `4xx`/`5xx` error response definitions for grader endpoints.
- Updated `contracts/schemas/rubric.json` (Cylia, task 4.1).

## Owner review (task 1.2)

Each owner checks the endpoints they implement or call, then ticks their line in a PR.

- [x] Nour (moe: `/v1/chat`, `/v1/exercises`; integration)
- [ ] Massa (rag: `/v1/chat`, `/v1/retrieve`; `chunk.json`)
- [x] Cylia (grader: `/v1/grade`, `/v1/verify`, `/v1/answer-guard`, `/v1/stats`; `rubric.json`)
- [ ] Abderraouf (`qa_item.json`; the harness calls `/v1/chat`, `/v1/grade`)
- [ ] Randa (front-end calls every endpoint)

## Rule after M0

Any change needs a PR touching this file, approved by every owner who uses the endpoint. Bump the minor version for additive changes, the major version for breaking ones.
