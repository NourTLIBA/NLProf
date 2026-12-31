# Approach B: a router and four task experts

_Draft, 31 December 2026._

## Idea

A tutor receives four kinds of request that call for different answers: explain something, summarise a lecture, write an exercise, or comment on an answer. Approach B trains one small adapter for each and lets a router choose. The mixture is at the level of the task, not of the token: one adapter answers the whole request. Requests that fit none of the four, such as greetings, go to the base model.

## Base model

All experts share Qwen3-4B-Instruct-2507 [16], also used in Approach A. On a free Colab Tesla T4, with 4-bit weights, the model takes 2.48 GiB. It generates 9.4 tokens per second, a training step on sequences of 1,024 tokens peaks at 6.17 GiB, and changing adapter takes 37 ms. One copy of the model with four adapters therefore fits easily in the 16 GB of that GPU.

## Training sets

| Expert | Training rows | Development rows | Source |
|---|---|---|---|
| Explainer | 305 | 55 | Course questions and their reference answers |
| Exercise writer | 305 | 55 | The same questions, asked for by topic and difficulty, with answer and marking grid as JSON |
| Feedback | 320 | 12 | 18 simulated submissions and 302 synthetic graded answers |
| Summariser | 213 | 20 | Parts of 14 lectures and a summary of each |

Much of this material is synthetic, which limits what the experts can learn. The lecture summaries were written by a larger language model and still need a check by a person. The synthetic feedback rows are built by rule from the marking grids, without a language model: they reuse the wording of the grid and give each criterion full marks or none. No row comes from a test question, and an automated test checks this.

## Router

The router encodes the request with a small sentence encoder (all-MiniLM-L6-v2) and applies a logistic regression with five classes. It is trained on requests produced from hand-written templates. The regularisation is chosen by cross-validation with whole templates left out, so that it is judged on phrasings it has not seen.

Version 1 routed 85 of 100 hand-written requests correctly (95% interval 77% to 91%), below our target of 90%. Most errors were answers sent for marking that went to the explainer, because a student's answer looks like a question about the same topic. Version 2 has more templates for that class and reaches 88 of 100. Its errors were studied on the same 100 requests, so this second number is optimistic and not a test result.

These requests are short. On the development rows of the experts, most of which contain a pasted slide, question or answer, version 2 was right only 92 times out of 142, and 5 times out of 20 for summaries: the topic of the pasted text decided the route. Version 3 embeds only the instruction of a request longer than 20 words. It is right 116 times out of 142 (20 of 20 for summaries).

Version 3 still confused two requests that share their words: "answer this exam question" and "write an exam question". It sent 53 of the 55 development questions, phrased as in our evaluation, to the exercise writer. Version 4 has more templates for both. It sends 54 of those 55 to the explainer, is right 128 times out of 142 on the rows with pasted text, and 90 times out of 100 on the short requests. On 20 requests written by another team member it is right 16 times, against 18 for version 2. The final score needs new requests that did not guide any version. Routing takes a few tens of milliseconds on a laptop processor.

When the interface knows the task, as on the exercise page, it says so and the router is skipped.

## Training the experts

Each expert is a LoRA adapter [7] of rank 16 (scaling 32, dropout 0.05), trained with AdamW at a learning rate of 2 × 10⁻⁴ on the 4-bit base model [8]. The loss is computed only on the answer. Rows longer than the limit are left out, not cut. The loss on the development rows is measured before training and after each epoch, and the adapter of the best epoch is kept, because later epochs can fit the few training rows too closely.

The loss on the development rows, before training and for the adapter that was kept:

| Expert | Before | After | Kept epoch |
|---|---|---|---|
| Explainer | 3.523 | 1.050 | 2 of 3 |
| Exercise writer | 2.242 | 0.893 | 2 of 3 |
| Feedback | 4.394 | 1.411 | 1 of 3 |
| Summariser | 3.275 | 0.870 | 2 of 3 |

The loss fell for all four, but this did not mean better answers. In a first look at three development rows for each expert, the feedback expert gave a wrong mark all three times and the explainer gave wrong numbers in two of three. On one of those two, the base model alone reached the correct values before its answer was cut at 400 tokens. The exercise writer gave one usable exercise of three. The summariser gave three summaries in the expected format that were mostly faithful. This check is small, its rows were not chosen at random, and it was read by an AI assistant and not by a team member (`results/moe_4b/samples_review.md`).

A likely reason is the training material. The reference answers are short, so the explainer learned to leave out the working. The feedback rows do not show the marking grid, so the expert cannot know what is expected. We therefore use only the summariser and the exercise writer as trained adapters. Explanations and feedback come from the untrained base model with the prompt of that task, and marks come from the grader.

## Does choosing the expert matter?

We compared ways of choosing the expert on 48 development rows, 12 for each task, with the light 0.6B experts. The value is the average loss on the reference answer, and lower is better.

| How the expert is chosen | Loss |
|---|---|
| Always the right expert | 1.367 |
| Chosen by the router (88% right on these rows) | 1.453 |
| The best single expert for everything | 1.954 |
| Base model with the prompt of the task | 2.541 |

Each expert has the lowest loss on its own task, and the router keeps about 85% of the gain of perfect routing over a single expert. With version 2 of the router, right on 60% of these rows, the loss was 1.664. This was measured on the small model with all four adapters, not on the 4B model or the final setup, and, as shown above, a lower loss does not prove better answers. An adapter trained on all tasks together was not tried.

## Answering

The service keeps one base model in memory and activates the chosen adapter for each request. Explanations, summaries and feedback use the most likely token at each step, so the same request gives the same answer. Exercises are sampled at temperature 0.7, otherwise every request would give the same question. An exercise must be a valid JSON object with a question, an answer and a marking grid. If it is not, the service tries once more and then returns an error, never a broken exercise. The grid is returned in the format of the grader, so a generated exercise can be marked like a course question.

The questions of our evaluation are exam questions, which the router sends to the explainer. As the explainer is the base model with a prompt, that comparison sets retrieval against the same model without retrieval. It does not measure the two trained adapters.

Every response names the expert that answered and says when it is only the base model with a task prompt.
