# Dataset card: MoE expert training sets (task 2.2)

Status: **pipeline ready, data pending.** The builder (`data_prep/build_expert_sets.py`) runs and is tested; the sets fill up as the seed set (5.1), dataset v1 (5.3), the chunked corpus (3.3) and the simulated submissions (5.5) land. Target: at least 200 examples per expert by Thu 17 Dec (M1).

## Files

Generated in `services/moe/data/experts/` (git-ignored if large; push to the Hugging Face Hub as a private dataset):

| File | Expert | Built from | Target size |
|---|---|---|---|
| `explainer.jsonl` | explainer | Q&A items: question → reference answer | ≥ 200 |
| `exercise.jsonl` | exercise generator | Q&A items: topic + difficulty request → question, answer, rubric (JSON) | ≥ 200 |
| `feedback.jsonl` | grading feedback | graded submissions (5.5) + synthetic partial/wrong answers | ≥ 200 |
| `summariser.jsonl` | summariser | course chunks + teacher-written summaries | ≥ 200 |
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

Items in the frozen **test** split (5.4) are never written to any training set. The builder drops them; `test_build_expert_sets.py` checks this.

## Known limitations

- Template phrasings are English only; add French phrasings once the corpus is in.
- Teacher-generated summaries and feedback can contain errors; spot checks are logged in this card.
