# Router v3 (task 2.3)

**Accuracy on the development requests: 87/100 = 87%** (95% interval 79% to 92%). Version 1 had 85%, version 2 had 88%.

This is not a final test score. The errors of version 1 on these same 100 requests were used to add training templates, so this number is optimistic. The target of 90% must be checked on new requests (N9b).

- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`, then logistic regression with C = 100.
- Training set: 650 template-based requests. Cross-validation on unseen templates: 84.2%.
- Prompts of `eval/tasks_prompts.jsonl`, by another author: 18/20 right.
- Routing time on a laptop CPU: 16 ms per request.

Confusion matrix on the development requests (rows: true task, columns: predicted task):

| | summarize | explain | exercise | feedback | general |
|---|---|---|---|---|---|
| **summarize** | 17 | 0 | 0 | 2 | 1 |
| **explain** | 1 | 16 | 0 | 2 | 1 |
| **exercise** | 2 | 0 | 16 | 1 | 1 |
| **feedback** | 0 | 1 | 0 | 19 | 0 |
| **general** | 0 | 0 | 1 | 0 | 19 |

Requests with pasted text (development rows of the experts):

| Task | Version 2 | Version 3 |
|---|---|---|
| explain | 25/55 | 35/55 |
| summarize | 5/20 | 20/20 |
| exercise | 52/55 | 52/55 |
| feedback | 10/12 | 9/12 |

Version 2 embedded the whole request, so the pasted text decided the route. Version 3 embeds only the instruction when a request has more than 20 words. The change was chosen on the experts' training rows. The development rows use the same few opening phrases, so real requests can be harder.

Misrouted requests:

- summarize → general: Boil this slide deck down to five bullets.
- summarize → feedback: Turn the section on smoothing into a cheat sheet.
- summarize → feedback: Compress these three pages on attention into half a page.
- explain → general: What does perplexity measure?
- explain → feedback: Derive the gradient of the softmax with respect to its inputs.
- explain → summarize: What is the role of the forget gate in an LSTM?
- explain → feedback: Tell me how BM25 scores a document.
- exercise → feedback: Set me a derivation problem on softmax.
- exercise → summarize: I'd like a buggy piece of code on attention that I have to fix.
- exercise → general: Got any training problems on edit distance?
- exercise → summarize: Create a homework sheet about n-gram smoothing.
- feedback → explain: Could you give comments on my implementation of cosine similarity? return a @ b
- general → exercise: I'm stressed about the exam.

Also tried and dropped: adding 95 open course questions as explain requests. It gave 80% on the development requests (version 2).

**Limits.** The 100 requests were written by the same author as the training templates, not collected from students, and all are in English. Accuracy on real student requests may be lower.

Reproduce: `python -m services.moe.router.train_router`
