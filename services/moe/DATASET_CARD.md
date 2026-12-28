# Dataset card: MoE expert training sets (task 2.2)

Status (28 December 2026): **two of four sets reach the target of 200.** Row counts when the builder runs on the data of PR 2 (dataset v1, split v1, 30 simulated submissions):

| Expert | Train rows | Dev rows | Still needed |
|---|---|---|---|
| explainer | 260 | 55 | – |
| exercise | 260 | 55 | – |
| feedback | 18 | 12 | synthetic graded answers |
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
3. **Feedback (synthetic + real).** The 30 graded submissions (5.5) are expanded by asking a teacher model to write partial and wrong answers for train items, then grading them against the item's rubric; 10% spot-checked.
4. **Router.** Prompt templates are varied (several phrasings per task) so the router does not learn the template.

## Leakage rule

The split comes from `data/split_v1/split.json`. Training files hold **train** items only and dev items go to separate `_dev` files. Test items, the four items kept apart and any item missing from the split file are dropped, and repeated questions are used once. `test_build_expert_sets.py` checks this.

## Known limitations

- Template phrasings are English only; add French phrasings once the corpus is in.
- Teacher-generated summaries and feedback can contain errors; spot checks are logged in this card.
