# data

Small files only (manifests, qa/, rubrics/). Raw PDFs stay in Drive. Owner of qa/: Abderraouf (WBS 5).

A set of **387 questions** with reference answers and marking rubrics for a university Natural Language Processing course (topics T01 to T14). It is used to evaluate course-tutor systems, with a fixed train / dev / test split.

| | |
|---|---|
| Questions | 387 (`QA001` to `QA387`) |
| Rubrics | 387, one per question (`RUB001` to `RUB387`) |
| Topics | 14 course topics (T01 to T14) |
| Question types | derivation, mcq, theory, code_output, code_debug |
| Split | train 260 / dev 55 / test 68 (frozen) / 4 kept apart |

## 1. Files

```
data/
├── qa/
│   ├── dataset_v1.jsonl        # questions and reference answers
│   └── meta_v1.json            # source, split mark, type, topics, answer basis
├── rubrics/
│   └── rubrics_v1.jsonl        # marking grids, linked by rubric_id
└── split_v1/                   # written by split_dataset.ipynb
    ├── train.jsonl   train_rubrics.jsonl
    ├── dev.jsonl     dev_rubrics.jsonl
    ├── test.jsonl    test_rubrics.jsonl
    ├── meta_v1_split.json      # meta with final split and exercise group
    ├── split.json              # id -> split, seed and settings
    └── test_hash.txt           # SHA-256 of the frozen test set
```

## 2. Question format (`dataset_v1.jsonl`)

One JSON object per line.

| Field | Description |
|---|---|
| `id` | Question id, `QA001` to `QA387` |
| `type` | `theory`, `derivation`, `mcq`, `code_output` or `code_debug` |
| `topic_ids` | One or two course topics, such as `["T03"]` |
| `difficulty` | Integer from 1 (easy) to 3 (hard) |
| `question_md` | The question in Markdown, self-contained (data and options included) |
| `reference_answer_md` | The reference answer in Markdown, with the working |
| `rubric_id` | Id of the rubric in `rubrics_v1.jsonl` |
| `source` | Id of the resource the question comes from |
| `code`, `tests` | Code questions only: the snippet, and the unit tests for `code_debug` |

## 3. Rubric format (`rubrics_v1.jsonl`)

```json
{"id": "RUB010", "criteria": [
  {"name": "Correct result", "points": 0.6, "expected": "...", "type": "maths"}
]}
```

Each criterion has a `name`, `points`, an `expected` answer and a `type`:

| Type | What it checks |
|---|---|
| `concept` | Conceptual correctness and completeness |
| `maths` | Formulas, intermediate steps and numerical results |
| `code_test` | Code behaviour and expected output |

Points follow the original exam or quiz marks when they exist, so totals are not normalised. Number of criteria per rubric: 1 criterion in 219 rubrics (57%), 2 in 96 (25%), 3 in 71 (18%), 4 in 1.

**Code questions** use a shared grid whose weights depend on difficulty:

| Output prediction | Easy (1.0) | Medium (1.5) | Hard (2.0) |
|---|---|---|---|
| Exact predicted output | 0.5 | 0.75 | 1.0 |
| Execution trace and intermediate values | 0.25 | 0.5 | 0.5 |
| Explains the underlying mechanism | 0.25 | 0.25 | 0.5 |

| Debugging | Easy (1.0) | Medium (1.5) | Hard (2.0) |
|---|---|---|---|
| Identifies the root-cause bug | 0.4 | 0.5 | 0.75 |
| Corrected code passes all unit tests | 0.4 | 0.75 | 0.75 |
| Explains why the fix works | 0.2 | 0.25 | 0.5 |

### Fall 2025 quizzes (added 31 December 2026)

`qa/quizzes_fall2025.jsonl` (QZ001 to QZ045) and `rubrics/quizzes_fall2025.jsonl` hold 45 new multiple-choice questions from two quizzes: E07 (quiz 1, 22 questions) and E08 (quiz 2, 23 questions). They are **training questions only** and carry `"split": "train"` themselves. Dataset v1, its split and the frozen test set are unchanged, so the tables below still describe the 387 questions of v1.

The quiz 2 questions that were reused in the January 2026 final exam are left out, because that exam is in the test set. The remaining questions were compared with the test questions by sentence similarity: the closest pairs are about the same topic but ask something else. The source PDFs and their allowed use are listed in [`exams/README.md`](exams/README.md).

## 4. Metadata (`meta_v1.json`)

Per question: `source`, `split` (the mark used when freezing the test set), `type`, `topic_ids`, and optionally:

- `answers: "written"`, meaning the reference answer was authored for this dataset because the source gives no published solution (113 questions). Other questions use the solution of their source.
- `ref`, the slide numbers of the lecture a question comes from (lecture questions).

`split_v1/meta_v1_split.json` adds the final `split` and the exercise `group` of each question.

## 5. Distributions

### Types and difficulty

| Type | Questions | Share |
|---|---|---|
| derivation | 152 | 39% |
| mcq | 122 | 32% |
| theory | 58 | 15% |
| code_output | 31 | 8% |
| code_debug | 24 | 6% |

| Difficulty | Rule | Questions | Share |
|---|---|---|---|
| 1 Easy | One fact or definition, or one direct step | 177 | 46% |
| 2 Medium | Needs understanding or several calculation steps, or reading or fixing code | 186 | 48% |
| 3 Hard | Long multi-step work or several concepts combined | 24 | 6% |

### Topics

88 questions carry two topics, so the counts add up to more than 387.

| Topic | Name | Questions |
|---|---|---|
| T01 | Introduction to NLP | 9 |
| T02 | Regex, tokenization, edit distance | 64 |
| T03 | N-gram language models | 64 |
| T04 | Text classification (Naive Bayes, logistic regression) | 52 |
| T05 | Vector semantics and embeddings | 43 |
| T06 | Neural networks | 18 |
| T07 | RNNs and LSTMs | 21 |
| T08 | Transformers | 63 |
| T09 | Large language models | 36 |
| T10 | Masked language models | 35 |
| T11 | QA, information retrieval, RAG | 14 |
| T12 | Parsing | 18 |
| T13 | Fine-tuning | 20 |
| T14 | Evaluation | 19 |

### Sources

| Source | Resource | Questions |
|---|---|---|
| E01 | Resit exam 2025 (39) and midterm 13/11/2025 (24) | 63 |
| E05 | Final exam 2025 | 45 |
| U01 | Tutorial sheet, chapters 2 to 4 | 42 |
| X02 | UT Austin CS388 midterm (fall 2023) | 38 |
| E06 | Final exam 2025–2026 | 36 |
| H01 | Hugging Face course notebooks | 34 |
| B06 | Python NLP exercises | 24 |
| L10 | Lecture, chapter 10 (Large language models) | 23 |
| E04 | Quiz with answers | 21 |
| E02 | NLP quiz, chapters 1 to 9 | 16 |
| L11 | Lecture, chapter 11 (Masked language models) | 16 |
| E03 | Midterm 2024 | 15 |
| U02 | Homework 1 (language models, finite-state transducers) | 13 |
| X03 | UT Austin CS371N midterm (fall 2023) | 1 |

## 6. Split

| Split | Questions | Share | Reference answers authored for the dataset |
|---|---|---|---|
| train | 260 | 67% | 102 |
| dev | 55 | 14% | 11 |
| test | 68 | 18% | 0 |
| kept apart | 4 | 1% | – |

### Test set (frozen)

The **68 questions marked `test`** come from the 2025–2026 exams (midterm of 13/11/2025 and final of 2025–2026) and 8 code questions. They are held out for the final evaluation. A SHA-256 hash of all test questions and rubrics is stored in `test_hash.txt`; the notebook checks it on every run and stops if the test set has changed.

| Topic | T01 | T02 | T03 | T04 | T05 | T06 | T07 | T08 | T09 | T10 | T11 | T12 | T13 | T14 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Test questions | 2 | 7 | 11 | 17 | 7 | 9 | 7 | 15 | 1 | 0 | 1 | 2 | 0 | 4 |

By type, the test set has 38 derivation, 12 mcq, 10 theory, 4 code_output and 4 code_debug questions. Topics T10 and T13 are covered by train and dev.

### Dev set

55 questions (target 55 ± 2) chosen by random search (seed 42, 5,000 trials). The search minimises the difference between the dev mix and the train/dev pool in question type, difficulty and topic, and requires every topic with at least 10 pool questions to appear.

### Exercise groups

Parts of one exercise share data, so each exercise stays in a single split. The 387 questions form 242 groups (200 single questions, 42 groups of 2 to 10). Groups come from questions of the same source that start with the same text, plus a list of exercises defined by hand.

### Kept apart

`QA005`, `QA039`, `QA087` and `QA123` are not used in train or dev, so that the test set stays independent of the training material.

### Split distributions (approximate shares)

| | train | dev | test |
|---|---|---|---|
| derivation | 36% | 36% | 56% |
| mcq | 35% | 29% | 18% |
| theory | 14% | 18% | 15% |
| code_output | 9% | 7% | 6% |
| code_debug | 6% | 9% | 6% |
| easy | 44% | 44% | 51% |
| medium | 50% | 49% | 43% |
| hard | 6% | 7% | 6% |


### Note for the RAG owner: using the test set

The test set is the final exam of the systems. It only gives an honest score if the systems have never seen those questions or their answers.

**Do not put in the knowledge base or index:**
- `split_v1/test.jsonl` and `split_v1/test_rubrics.jsonl`
- the exams the test questions come from (midterm 13/11/2025 and final 2025–2026), with or without solutions
- the file "NLP all previous exams" (E01), because it contains the 13/11/2025 midterm. Use a copy without those pages.

**How to work:**
1. Build and tune the system (chunking, retrieval, prompts, settings) with **train** and **dev**.
2. Fix the settings.
3. Run the **test** set **once** per system, with those settings, and report the scores.
4. Do not change the settings after seeing the test scores. If you do, say it in the report.

**Quick check before the final run:** search the index for a sentence from a few test questions. Nothing should come back.

The same rule applies to any model that is trained or fine-tuned: never train on the test questions.