# Dataset card: MoE expert training sets (task 2.2)

Status (31 December 2026): **three of four sets reach the target of 200.** Row counts from dataset v1, split v1, the 45 Fall 2025 quiz questions and the 30 simulated submissions:

| Expert | Train rows | Dev rows | Still needed |
|---|---|---|---|
| explainer | 305 | 55 | – |
| exercise | 305 | 55 | – |
| feedback | 320 (18 simulated submissions, 302 synthetic) | 12 | – |
| summariser | 0 | 0 | course chunks, then teacher summaries |

## Files

Generated in `services/moe/data/experts/` (git-ignored if large; push to the Hugging Face Hub as a private dataset):

| File | Expert | Built from | Target size |
|---|---|---|---|
| `explainer.jsonl` | explainer | Q&A items: question → reference answer | ≥ 200 |
| `exercise.jsonl` | exercise generator | Q&A items: topic + difficulty request → question, answer, rubric (JSON) | ≥ 200 |
| `feedback.jsonl` | grading feedback | graded submissions (5.5) + synthetic partial/wrong answers | ≥ 200 |
| `summariser.jsonl` | summariser | course chunks + teacher-written summaries | ≥ 200 |
| `<expert>_dev.jsonl` | same expert | dev-split rows, for validation loss only | – |
| `summariser_todo.jsonl` | (work queue) | chunks still waiting for a teacher summary | – |
| `router.jsonl` | router (2.3) | every user prompt above, labelled, plus "general" chit-chat | ≥ 1,000 |

## Format

Chat format, one JSON object per line: `messages` (system, user, assistant), plus `expert`, `source` (knowledge-graph resource id), `topic_ids` (T01..T20) and `split`.

## How the sets reach 200 each

1. **Real data first.** Every train/dev Q&A item gives one explainer and one exercise example. Dataset v1 (≥ 300 items, 5.3) alone covers the explainer and exercise targets.
2. **Summariser (synthetic).** For each chunk in `summariser_todo.jsonl`, a teacher model writes a summary following the summariser system prompt; a team member spot-checks 10%. The summary is stored in the chunk's `summary_md` and the builder is rerun.
3. **Feedback (synthetic + simulated).** `synthetic_feedback.py` adds one graded answer per train item, marked `"synthetic": true`. No language model writes them. MCQ: the right option or a wrong one. Several criteria: an answer that covers some of them, copied from the marking grid. One criterion: the reference answer, or the reference answer of an unrelated question.
4. **Router.** Prompt templates are varied (several phrasings per task) so the router does not learn the template.

## Leakage rule

The split comes from `data/split_v1/split.json`. Training files hold **train** items only and dev items go to separate `_dev` files. Test items, the four items kept apart and any item without a split are dropped, and repeated questions are used once. `test_build_expert_sets.py` checks this.

## Known limitations

- Template phrasings are English only; add French phrasings once the corpus is in.
- Synthetic feedback answers reuse the wording of the marking grid, so they are easier to mark than real student answers. Each criterion gets full marks or zero, never partial marks.
- Teacher-generated summaries can contain errors; spot checks are logged in this card.
