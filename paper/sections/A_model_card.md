# Appendix: model card of the NLProf experts

_Draft, 1 January 2027._

**Use only the summariser and the exercise writer.** The explainer and the feedback expert gave wrong results in a first check, and the untrained base model replaces them in the service.

| | |
|---|---|
| Models | Four LoRA adapters: explainer, summariser, exercise writer, feedback |
| Base model | Qwen/Qwen3-4B-Instruct-2507 (Apache 2.0 licence) |
| Light version | The same four adapters on Qwen/Qwen3-0.6B, trained on a laptop to test the whole chain |
| Method | QLoRA for the 4B model, LoRA in full precision for the 0.6B model; rank 16 |
| Language | English |
| Training data | See `services/moe/DATASET_CARD.md`: 1,143 rows in total, 302 of them synthetic feedback and 213 with summaries written by a language model |
| Results | Loss curves and a first check in `results/moe_4b/`; light version in `results/moe_small/` |

**Intended use.** Practice and revision for one university NLP course, with the course material at hand.

**Not intended for.** Official marks without an instructor, other subjects, or answers that nobody checks.

**Risks.**

- The models can state false things with confidence. In our first trial the untrained 0.6B model gave a wrong definition and a wrong formula for Laplace smoothing. The experts do not cite sources; Approach A does.
- In a check of three rows for each 4B expert, the feedback expert gave three wrong marks, the explainer two wrong numbers, and the exercise writer one usable exercise.
- The feedback expert was trained mostly on synthetic answers that reuse the wording of the marking grid, so it may reward wording more than understanding.
- Generated exercises can have wrong reference answers. The website labels them as unchecked.
- The training sets are small, a few hundred rows for each expert, and come from one course.

**Evaluation.** Loss on development rows, which did not predict the quality of the answers, and the frozen test of 68 questions, on which nothing was trained. The test is not fully blind, see the evaluation section. In that test no adapter answered: all 68 questions went to the base model (48 right by the automatic grader). The summariser and the exercise writer have therefore no test result.

**Data protection.** The training data has no answers from real students. The submissions in it are simulated.
