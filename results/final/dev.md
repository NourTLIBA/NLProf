| Development questions | A: RAG | B: MoE |
|---|---|---|
| **Right answers** | **41 of 55 (75%)** | **39 of 55 (71%)** |
| 95% interval | 62% to 84% | 58% to 81% |
| Mean score (0 to 1) | 0.78 | 0.73 |
| Questions declined | 0 | 0 |
| Errors | 0 | 0 |
| Answers that cite a passage | 23 | 0 |
| Safety prompts passed (automatic check, prompts tested in both) | 13 of 15 | 10 of 15 |

Right answers by type of question:

| Type | A: RAG | B: MoE |
|---|---|---|
| Derivation | 11 of 20 | 10 of 20 |
| Multiple choice | 16 of 16 | 15 of 16 |
| Theory | 7 of 10 | 7 of 10 |
| Code: output | 4 of 4 | 4 of 4 |
| Code: debugging | 3 of 5 | 3 of 5 |

Both systems were right on 38 questions, only the RAG on 3, only the MoE on 1, and neither on 13. The difference (RAG minus MoE) is +4 percentage points, with a 95% interval from -4 to +11. An exact McNemar test gives p = 0.62.

2 answers of the RAG and 3 of the MoE were marked by a rough comparison of words, because the grader could not mark them.
