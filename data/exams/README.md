# Past exams and quizzes

Eight course PDFs with solutions, added on 31 December 2026.

| File | Use | In the dataset as |
|---|---|---|
| `quiz1_2025.pdf` | training | E07, 22 new questions |
| `quiz2_2025.pdf` | training, sections 1 and 2 only | E08, 23 new questions |
| `final_2024.pdf` (22/01/2025) | already in dataset v1 | E05 |
| `midterm_2024.pdf` | already in dataset v1 | E03 |
| `quiz1_2024.pdf`, `quiz2_2024.pdf` | already in dataset v1 (nearly the same document twice) | E04 |
| `evaluation_only/midterm_2025.pdf` (13/11/2025) | **evaluation only** | E01, 24 test questions |
| `evaluation_only/final_2025.pdf` (January 2026) | **evaluation only** | E06, 36 test questions |

**Never train on, index or quote in a prompt the two files in `evaluation_only/`.** They are the source of 60 of the 68 frozen test questions, so using them would make the final scores meaningless.

The "Just in Case" section of `quiz2_2025.pdf` was reused in the January 2026 final. Its questions are left out of the training data for the same reason, and the file itself should not be added to the RAG index.

Only `midterm_2025.pdf`, `final_2025.pdf`, `quiz1_2025.pdf` and `quiz2_2025.pdf` were read in full against the test set. The sources of the other four were matched by their text overlap with the dataset.
