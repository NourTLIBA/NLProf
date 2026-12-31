# Appendix: model card of the NLProf experts

_Draft, 31 December 2026. "To add" marks results that do not exist yet._

| | |
|---|---|
| Models | Four LoRA adapters: explainer, summariser, exercise writer, feedback |
| Base model | Qwen/Qwen3-4B-Instruct-2507 (Apache 2.0 licence) |
| Light version | The same four adapters on Qwen/Qwen3-0.6B, trained on a laptop to test the whole chain |
| Method | QLoRA for the 4B model, LoRA in full precision for the 0.6B model; rank 16 |
| Language | English |
| Training data | See `services/moe/DATASET_CARD.md`: 1,143 rows in total, 302 of them synthetic feedback and 213 with summaries written by a language model |
| Results | To add from `results/` |

**Intended use.** Practice and revision for one university NLP course, with the course material at hand.

**Not intended for.** Official marks without an instructor, other subjects, or answers that nobody checks.

**Risks.**

- The models can state false things with confidence. In our first trial the untrained 0.6B model gave a wrong definition and a wrong formula for Laplace smoothing. The experts do not cite sources; Approach A does.
- The feedback expert was trained mostly on synthetic answers that reuse the wording of the marking grid, so it may reward wording more than understanding.
- Generated exercises can have wrong reference answers. The website labels them as unchecked.
- The training sets are small, a few hundred rows for each expert, and come from one course.

**Evaluation.** Loss on development rows, and the frozen test of 68 questions, on which nothing was trained or adjusted. To add for Approach B.

**Data protection.** The training data has no answers from real students. The submissions in it are simulated.
