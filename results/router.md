# Router v2 (task 2.3)

**Accuracy on the development requests: 88/100 = 88%** (95% interval 80% to 93%). Version 1 had 85%.

This is not a final test score. The errors of version 1 on these same 100 requests were used to add training templates, so this number is optimistic. The target of 90% must be checked on new requests (N9b).

- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`, then logistic regression with C = 10.
- Training set: 650 template-based requests. Cross-validation on unseen templates: 84.8%.
- Prompts of `eval/tasks_prompts.jsonl`, by another author: 18/20 right.
- Routing time on a laptop CPU: 14 ms per request.

Confusion matrix on the development requests (rows: true task, columns: predicted task):

| | summarize | explain | exercise | feedback | general |
|---|---|---|---|---|---|
| **summarize** | 17 | 0 | 0 | 2 | 1 |
| **explain** | 0 | 16 | 0 | 4 | 0 |
| **exercise** | 1 | 0 | 17 | 1 | 1 |
| **feedback** | 0 | 0 | 1 | 19 | 0 |
| **general** | 0 | 0 | 1 | 0 | 19 |

Misrouted requests:

- summarize → general: Boil this slide deck down to five bullets.
- summarize → feedback: Shorten this paragraph: Word2vec learns dense vectors by predicting context words from a target word, using negative sampling to avoid a full softmax.
- summarize → feedback: Compress these three pages on attention into half a page.
- explain → feedback: Can a unigram model capture word order, and if not why?
- explain → feedback: Derive the gradient of the softmax with respect to its inputs.
- explain → feedback: Does layer normalisation go before or after the residual connection, and does it matter?
- explain → feedback: When should I use F1 instead of accuracy?
- exercise → feedback: Set me a derivation problem on softmax.
- exercise → general: Got any training problems on edit distance?
- exercise → summarize: Create a homework sheet about n-gram smoothing.
- feedback → exercise: How did I do on this one? I answered B, because dropout is only used during training.
- general → exercise: I'm stressed about the exam.

Also tried and dropped: adding 95 open course questions as explain requests. It gave 80% on the development requests.

**Limits.** The 100 requests were written by the same author as the training templates, not collected from students, and all are in English. Accuracy on real student requests may be lower.

Reproduce: `python -m services.moe.router.train_router`
