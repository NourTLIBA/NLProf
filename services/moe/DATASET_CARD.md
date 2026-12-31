# Dataset card: MoE expert training sets (task 2.2)

Status (31 December 2026): **all four sets reach the target of 200.** Row counts from dataset v1, split v1, the 45 Fall 2025 quiz questions and the 30 simulated submissions:

| Expert | Train rows | Dev rows | Content |
|---|---|---|---|
| explainer | 305 | 55 | question, reference answer |
| exercise | 305 | 55 | request, question with answer and marking grid |
| feedback | 320 (18 simulated submissions, 302 synthetic) | 12 | answer, marks and comments |
| summariser | 213 | 20 | 233 lecture chunks with a written summary |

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
2. **Summariser (synthetic).** `make_chunks.py` cuts 14 lecture PDFs into 243 chunks of consecutive slides. Claude, a language model, read them and wrote 233 summaries (77 words on average, 2.6 times shorter than the slides), stored in `data/summaries/lectures.jsonl`. Ten chunks have no summary: title pages, reference lists and the translation examples of lecture 1. Formulas that are only pictures in the slides were rewritten from their standard form. Twenty chunks are kept for dev. The slide text is not in this repository, so `summariser.jsonl` can only be rebuilt with the lecture PDFs. The 10% spot check by a team member is **still open**.
3. **Feedback (synthetic + simulated).** `synthetic_feedback.py` adds one graded answer per train item, marked `"synthetic": true`. No language model writes them. MCQ: the right option or a wrong one. Several criteria: an answer that covers some of them, copied from the marking grid. One criterion: the reference answer, or the reference answer of an unrelated question.
4. **Router.** Prompt templates are varied (several phrasings per task) so the router does not learn the template.

## Leakage rule

The split comes from `data/split_v1/split.json`. Training files hold **train** items only and dev items go to separate `_dev` files. Test items, the four items kept apart and any item without a split are dropped, and repeated questions are used once. `test_build_expert_sets.py` checks this.

## Known limitations

- Template phrasings are English only; add French phrasings once the corpus is in.
- Synthetic feedback answers reuse the wording of the marking grid, so they are easier to mark than real student answers. Each criterion gets full marks or zero, never partial marks.
- Teacher-generated summaries can contain errors; spot checks are logged in this card.
