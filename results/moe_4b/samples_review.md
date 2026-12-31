# First look at the four 4B experts (N19), 31 December 2026

Base model Qwen3-4B-Instruct-2507 in 4-bit on a T4, adapters loaded by `services/moe/model.py`. The first 3 dev items of each expert, answers limited to 400 new tokens. The raw answers are in the school Drive, `NLProf/moe_training/results/moe_samples_4b.json`.

This is a small check read by Claude, not an evaluation: 3 items per expert, not chosen at random, and not checked by a team member.

| Expert | Result on 3 items | Base model alone, same items |
|---|---|---|
| Explainer | 1 correct. Two wrong numbers: 0.167 instead of 1/150 for Naive Bayes, and 0.090 / 0.910 instead of 0.018 / 0.982 for softmax. Answers are short, without working. | Long worked answers, all three cut at 400 tokens. The softmax values it reached were correct. |
| Exercise generator | 1 usable (MCQ). One asks for a confusion matrix without giving predictions. One has incoherent code and invalid JSON. Valid items use our marking grid fields. | 2 usable questions, 1 cut at 400 tokens. Its marking grids do not use our field names. |
| Feedback | 0 correct marks. Zero for two answers worth full marks, and full marks for a wrong one. | Gives high marks to the good answers, but invents its own grid. Found that the bigram probability is 0 in the third. |
| Summariser | 3 in the expected format and mostly faithful. One takeaway is true only for bigrams, another is vague. | Faithful but much longer, two of three cut at 400 tokens. |

## Reading

- A low dev loss did not mean correct answers. The adapters learned the format and the short style of the reference answers.
- The feedback training rows are mostly synthetic, and their wrong answers are texts copied from other questions. The prompts do not contain the marking grid either, so the expert cannot know what is expected. It should not mark students.
- The explainer learned to give short final answers, which removes the step-by-step working that the base model uses to calculate.
