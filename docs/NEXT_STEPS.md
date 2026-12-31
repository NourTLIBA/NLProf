# Next steps: Nour and Randa

_Written Monday 28 December 2026, from the state of GitHub that evening. Internal freeze: Thursday 31 December, 23:59. Hard deadline: Saturday 2 January 2027, 23:59._

**A step is one atomic increment:** one person, one sitting, one visible output, one commit. Tick the box in the commit that finishes the step. Steps are in order of urgency. Task numbers in brackets refer to `README.md`.

## Status on 31 December

PRs 2, 3 and 4 are in `main`. Everything below that is ticked for Nour and Randa is on the branch `nour`, not in `main` yet (N6b). The table and the problems in this section describe 28 December.

## Where the repo stands

| Member | README tasks ticked on `main` | Work on their branch, not on `main` yet |
|---|---|---|
| Nour | 2 of 13 | nothing new since 9 December |
| Massa | 8 of 9 | RAG service and 3 notebooks on `massa`; CI green, **no pull request** |
| Cylia | 7 of 9 | grader, plus an answer guard (6.2, not ticked), in PR 3; CI green |
| Abderraouf | 0 of 9 | files for 5.1 to 5.6 and 6.3 in PR 2; **CI red** (lint, after the harness commit) |
| Randa | 0 of 9 | no commits on `randa` yet |

`main` has only received README edits since PR 1 was merged on 9 December. On `main`, all three services are still mocks. On that evening there was no front-end, no paper section and no result file on any branch.

### Problems found while checking

1. **Test-set leak in the MoE data builder.** `dataset_v1.jsonl` has no `split` field (the split is in `data/split_v1/`), so the builder treats every item as training data. Run on Abderraouf's data, it put 68 of the 68 frozen test questions into the training sets, labelled dev questions as train, and counted 19 seed questions twice. No expert has been trained yet, so nothing is contaminated. Fixed by N1 (28 December): on the same data the training sets now hold 260 train items, with 0 test, 0 dev and 0 duplicate questions.
2. **Merge order matters.** PR 2, then PR 3, then `massa` merges without conflicts. If PR 3 goes in before PR 2, PR 2 conflicts in 8 files. The branch `nour` (Nour's steps) goes **last**: merged after the other three it has no conflict, merged first it makes PR 2 conflict in 9 files. It is on hold, without a pull request, until then.
3. **The dashboard lost its data.** PR 3 replaces the `/v1/stats` response: `per_topic`, `common_mistakes` and `plagiarism_flags` are gone, and only submission counts remain. Task 7.5 needs those fields. See N4 and R10.
4. **The course chunks are not in the repo.** The summariser training set needs them (N10).

## Nour

### Tuesday 29 December: unblock everyone

- [x] **N1** (2.2) Make the dataset builder respect `data/split_v1/` and skip duplicates. _Done when: a test proves that no test, dev or kept-apart item is in the training rows._
- [x] **N2** (2.2) Make the builder read `eval/simulated_submissions.jsonl`. _Done when: `feedback.jsonl` is not empty and a test covers the format._
- [x] **N3** (1.4) Merge PR 2 into `main`, first. _Needs: Abderraouf's lint fix. Done when: `main` is green with the dataset on it._
- [x] **N4** (1.2) Settle `/v1/stats` with Cylia: put the three dashboard fields back, or agree that the dashboard uses another source. _Done when: the decision is in `contracts/CHANGELOG.md`._ **31 Dec:** the website keeps its own gradebook; the contract does not change. Cylia can still object.
- [x] **N5** (1.4) Merge PR 3 into `main`. _Needs: N3, N4._
- [x] **N6** (1.4) Get a pull request opened from `massa` and merge it. _Needs: N5._
- [x] **N6b** (1.4) Open the pull request for `nour` and merge it. _Needs: N3, N5, N6._ **31 Dec:** merged as PR 5.
- [x] **N7** (2.1) Run `bench_model.py` on a Colab or Kaggle T4 and fill in the "Measured" column of `MODEL_CHOICE.md`. _Done when: the result JSON is in `results/`. Cells to run: [`services/moe/train/README.md`](../services/moe/train/README.md)._ **31 Dec:** weights 2.48 GiB, training peak 6.17 GiB, 9.4 tokens/s.
- [x] **N8** (2.3) Build the router set: a scripted training set with a fixed seed, and 100 hand-written held-out requests that are not in it.
- [x] **N9** (2.3) Train router v1 and save accuracy and the confusion matrix. _Result: 85% on the held-out requests, below the 90% target. Most errors are feedback requests sent to the explainer. See `results/router.md`._
- [ ] **N9b** (2.3) Collect 100 new requests from the five team members (20 each, 4 per task), as a fresh test set. _The first 100 have been looked at, so they can guide improvements but can no longer give the final score._
- [ ] **N9c** (2.3) Improve the feedback class and measure router v2 once on the new set. _Needs: N9b. Task 2.3 is done at 90% or more._ **31 Dec:** version 2 is trained and gets 88 of the 100 old requests right (feedback class 19 of 20). Version 3 reads only the instruction of a long request: 87 of 100, and 116 of 142 on requests with pasted text (version 2: 92). The final score still needs N9b.
- [x] **N10** (2.2) Get the chunk file from Massa and write 200 teacher summaries, 10% checked by hand. _Done when: `summariser.jsonl` has at least 200 rows._ **31 Dec:** 213 training and 20 development rows. The summaries were written by a language model; the 10% check by a person is still open.
- [x] **N11** (2.2) Expand the feedback set with synthetic graded answers on train items only. _Done when: `feedback.jsonl` has at least 200 rows and the dataset card says which are synthetic._ **31 Dec:** 320 rows, 302 of them synthetic.

### Wednesday 30 December: approach B runs

- [x] **N12** (2.4) Write one QLoRA training script that takes the expert name as an argument. _Script written on 28 December and tested by training a tiny model on a CPU. Done when: a 10-step run finishes on a T4 ([cells to run](../services/moe/train/README.md))._ **31 Dec:** 10-step check and full runs started on a Colab T4.
- [ ] **N13** (2.4) Train the explainer. _Done when: the adapter is on the Hugging Face Hub and the loss curve is in `results/`._ **31 Dec:** trained on Colab, loss curve in `results/moe_4b/`, adapter in the school Drive and not on the Hub. Its calculations are often wrong, so the base model is used instead.
- [ ] **N14** (2.5) Train the exercise generator. _Same condition._ **31 Dec:** trained, same places as N13.
- [ ] **N15** (2.4) Train the summariser. _Same condition. Needs: N10._ **31 Dec:** trained, same places as N13.
- [ ] **N16** (2.5) Train the feedback expert. _Same condition. Needs: N11._ **31 Dec:** trained, same places as N13. Its marks are wrong, so the base model is used instead.
- [x] **N17** (2.6) Serve `/v1/chat` from `services/moe`: router, then expert, then answer. _Done when: contract tests pass with a stand-in generator._
- [x] **N18** (2.6) Serve `/v1/exercises`. _Done when: contract tests pass._
- [x] **N18b** (2.6) Return the generated marking grid in the inline rubric format of PR 3, so that `/v1/grade` accepts generated exercises. _Needs: N5. R7 uses it._
- [x] **N19** (2.6) Load the real model and adapters in the service. _Done when: one real answer per expert is saved in `results/`._ **31 Dec:** light 0.6B experts in `results/moe_answers.md`, first check of the 4B experts in `results/moe_4b/samples_review.md`.
- [ ] **N20** (1.4) Replace the mocks in `docker-compose.yml` with the real services and run the smoke test. _Done when: the output is in `docs/integration.md`._ **31 Dec:** the endpoint check passes with the real MoE (0.6B model) and the real grader, started without containers. CI builds and starts both real images, without a model. The RAG is still a mock there.

**Cut line, Wednesday 20:00.** If an expert is not trained by then, serve it as the shared base model with that expert's system prompt, and say so in the paper. A working router with some untrained experts can be demonstrated; an unfinished service cannot.

### Thursday 31 December: write and freeze

- [x] **N21** (2.7) Run the ablation: learned router, oracle routing, single adapter. _Done when: `results/moe_ablation.md` exists. First step to drop if time runs out._ **31 Dec:** done with the light 0.6B experts.
- [x] **N22** Paper: system architecture section. _Drafted in `paper/sections/04_system_architecture.md`; two statements to check after N4 and N20 are listed at its end._
- [x] **N23** Paper: Approach B method section. **31 Dec:** draft; the results of the experts are missing.
- [x] **N24** Paper: model card. **31 Dec:** draft; the results of the experts are missing.
- [ ] **N25** (1.5) Build the archive and open it on another machine. **31 Dec:** `tools/build_archive.py` builds and checks the archive. Opening it on another machine is still to do.
- [ ] **N26** (1.5) Submit on Google Classroom. _At the latest Friday 1 January._

## Randa

Nothing here waits for the real services: every page can be built against the mock server (`cd services/mock && SERVICE=all uvicorn app:app --port 8000`).

### Tuesday 29 December: a front-end that runs

- [ ] **R1** Update the branch: `git checkout randa && git pull origin main`. _Done when: `services/mock` is on `randa`._ **31 Dec:** done on `nour` instead, with the rest of the website. `randa` has no commits yet.
- [x] **R2** (7.1) Streamlit skeleton with empty Chat, Exercises and Dashboard pages, reading the service addresses from the environment. _Done when: `streamlit run` opens it and `/health` of the mock is shown._
- [x] **R3** (7.2) Chat page: send a message, show the answer with Markdown, LaTeX and highlighted code.
- [x] **R4** (7.2) Show the sources (document and page) under each answer.
- [x] **R5** (7.3) RAG / MoE switch that changes the address called, and shows which expert answered.
- [x] **R6** (7.4) Exercise page: choose topic, type and difficulty, then show the generated exercise.
- [x] **R7** (7.4) Submit an answer to `/v1/grade` and show score, criteria and feedback.
- [x] **R8** (7.1) `services/frontend/Dockerfile`. _Done when: `docker compose --profile frontend up` serves port 8501._
- [ ] **R9** (7.7) Put the course paper template in `paper/` and check that it compiles. _Everyone's sections depend on this._ **31 Dec:** `paper/build.py` makes a PDF from the sections. The course template was not found: send it if there is one.

### Wednesday 30 December: dashboard and text

- [x] **R10** (7.5) Dashboard: show what `/v1/stats` returns. _Needs: the decision in N4 for per-topic scores, common mistakes and plagiarism flags._ **31 Dec:** from the gradebook of the website.
- [x] **R11** (7.5) CSV export of the dashboard table.
- [ ] **R12** (1.2) Tick the front-end line in `contracts/CHANGELOG.md` after using the endpoints.
- [x] **R13** (7.7) Paper: introduction.
- [x] **R14** (7.7) Paper: related work.
- [ ] **R15** (7.8) Pilot: 5 classmates, short quiz and helpfulness form. _Done when: `results/pilot.md` holds the real answers. If it cannot be held in time, the paper says that it was not run._
- [x] **R16** (7.6) `docs/demo_script.md`: 10 minutes, who says what.

### Thursday 31 December: assemble and freeze

- [x] **R17** (7.6) Screenshots of each page with the real services. _Needs: N20._ **31 Dec:** taken with the real grader and the light 0.6B model. The RAG is not shown.
- [ ] **R18** (7.7) Paper: abstract and conclusion. _Needs: the evaluation results (5.7)._
- [ ] **R19** (7.7) Assemble all sections and check that every number matches `results/`.
- [ ] **R20** (7.9) Commit the minutes of the Sunday meetings that took place.

## What these steps need from the others

| Who | What | Blocks |
|---|---|---|
| Abderraouf | Make `ruff` pass on PR 2 | N3, and every merge after it |
| Massa | Open a pull request from `massa`; share the chunk file | N6, N10 |
| Cylia | Agree on the `/v1/stats` fields | N4, N5, R10 |
| Abderraouf | Run the harness on both approaches (5.7) once N20 is done | R18, R19 |
