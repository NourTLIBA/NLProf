# Dataset

_Draft, 1 January 2027, prepared from data/README.md. Abderraouf to check._

## Questions

The dataset holds 387 questions on 14 topics of the course, each with a reference answer and a marking grid. They come from exams, quizzes, tutorial sheets, homework and lectures of the course, from two midterm exams of the University of Texas at Austin, and from public programming exercises.

| Type | Questions | Share |
|---|---|---|
| Derivation or calculation | 152 | 39% |
| Multiple choice | 122 | 32% |
| Theory | 58 | 15% |
| Output of a program | 31 | 8% |
| Debugging | 24 | 6% |

Difficulty is set by rule: 177 questions need one fact or one step, 186 need several steps or the reading of code, and 24 are long or combine concepts. For 113 questions the source gives no published solution, so the reference answer was written for this dataset. None of these is in the test set.

A marking grid lists criteria with points and the expected element. Most grids are short: 57% have a single criterion. Points follow the original exam when it gives them.

## Split

| Part | Questions | Use |
|---|---|---|
| Training | 260 | Training of the experts |
| Development | 55 | Choice of settings and instructions |
| Test | 68 | Final comparison |
| Kept apart | 4 | Not used, to keep the test independent |

The test questions are 60 from the two exams of 2025–2026 and 8 on code. Parts of the same exercise always stay in the same part of the split. The development questions were chosen by a random search that brings their types, difficulties and topics close to those of the remaining questions. A hash of the test questions and their grids is stored, and the evaluation program stops if they have changed.

The test set differs from the other parts: 56% of its questions are derivations, against 36% in the development part. Scores on the two are therefore not directly comparable.

Another 45 multiple choice questions, from two quizzes of Fall 2025, were added later for training and practice only. The questions reused in the January 2026 exam were left out of them, because that exam is in the test set.

## Simulated submissions

To test the grader without using the work of real students, 30 submissions were written for this project, of four kinds: good, partial, wrong and copied. Each has a mark given in the way an instructor would.
