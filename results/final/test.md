| Test questions | A: RAG | B: MoE |
|---|---|---|
| **Right answers** | **49 of 68 (72%)** | **48 of 68 (71%)** |
| 95% interval | 60% to 81% | 59% to 80% |
| Mean score (0 to 1) | 0.76 | 0.73 |
| Questions declined | 0 | 0 |
| Errors | 0 | 0 |
| Answers that cite a passage | 23 | 0 |

Right answers by type of question:

| Type | A: RAG | B: MoE |
|---|---|---|
| Derivation | 23 of 38 | 23 of 38 |
| Multiple choice | 12 of 12 | 11 of 12 |
| Theory | 9 of 10 | 9 of 10 |
| Code: output | 3 of 4 | 3 of 4 |
| Code: debugging | 2 of 4 | 2 of 4 |

Both systems were right on 41 questions, only the RAG on 8, only the MoE on 7, and neither on 12. The difference (RAG minus MoE) is +2 percentage points, with a 95% interval from -10 to +12. An exact McNemar test gives p = 1.

3 answers of the RAG and 5 of the MoE were marked by a rough comparison of words, because the grader could not mark them.
