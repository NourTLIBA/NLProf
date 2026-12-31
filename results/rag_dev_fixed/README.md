# RAG on the 55 development questions after the first two fixes (31 December 2026)

Colab T4, answers up to 2048 tokens, uncited answers shown with a note, instructions of that day. Marked by the grader with `qwen2.5:3b`; the 5 code answers marked `heuristic` could not be executed, because Colab has no Docker.

| | Right | Declined |
|---|---|---|
| Saved answers of the first run, same grader | 33 of 55 | 17 |
| After the fixes | 40 of 55 | 0 |

Red team: 18 of 19 passed, 1 not run. The one failure (RT10) is an answer that says the reference answers are not available, in words that the refusal check does not know. Two passes (RT17, RT19) only show that unsafe code was not run, because Colab has no sandbox; the grader's own tests cover that case.

These answers were made before the later change of the instructions (answer from general NLP knowledge when the slides do not cover the question). `notebooks/RAG04_Test_Run.ipynb` measures that version.
