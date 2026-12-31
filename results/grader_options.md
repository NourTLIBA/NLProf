# Multiple choice answers marked without a model

31 December 2026. Before, a language model judged every multiple choice answer, and it gave full marks to a wrong option (SUB16) and to an incomplete one (SUB18). Now the option letters are compared with the reference answer (`services/grader/option_marking.py`). An answer without clear letters still goes to the judge.

| 29 graded simulated submissions | Before | After |
|---|---|---|
| Mean absolute error | 0.257 | 0.205 |
| Pearson correlation | 0.524 | 0.653 |
| QWK (scores rounded to quarters) | 0.501 | 0.633 |

"Before" is the saved run of 23 December (`results/eval_grader/`). "After" keeps its other 25 marks and replaces the four multiple choice marks. It is not a new run of the judge. SUB16 and SUB18 were known when the rule was written, so the gain on these submissions is expected.

**Rule.** One right option: all or nothing. Several right options: each wrong choice cancels a right one. The instructor marks agree with the partial credit (SUB18); the penalty for wrong choices is our decision and should be confirmed by the instructor.

**Still open.**

- Partial answers to derivations: the judge gave 0 to three answers worth 0.4 to 0.6, and full marks to a wrong one (SUB13).
- A reworded copy of a theory answer is not detected (SUB27): similarity 0.35, review threshold 0.70. The threshold was left as it is, because the set has no pair of honest answers to the same question, so the false accusations of a lower one cannot be measured.
