# Router v1 (task 2.3)

**Held-out accuracy: 85/100 = 85%** (95% interval 77% to 91%; target 90%).

- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`, then logistic regression with C = 10.
- Training set: 646 template-based requests. Cross-validation on unseen templates: 81.7%.
- Routing time on a laptop CPU: 62 ms per request.

Confusion matrix on the held-out requests (rows: true task, columns: predicted task):

| | summarize | explain | exercise | feedback | general |
|---|---|---|---|---|---|
| **summarize** | 18 | 0 | 0 | 1 | 1 |
| **explain** | 0 | 18 | 0 | 1 | 1 |
| **exercise** | 1 | 1 | 17 | 0 | 1 |
| **feedback** | 0 | 7 | 1 | 12 | 0 |
| **general** | 0 | 0 | 0 | 0 | 20 |

Misrouted requests:

- summarize → general: Boil this slide deck down to five bullets.
- summarize → feedback: Shorten this paragraph: Word2vec learns dense vectors by predicting context words from a target word, using negative sampling to avoid a full softmax.
- explain → general: Walk me through the Viterbi recursion.
- explain → feedback: Can a unigram model capture word order, and if not why?
- exercise → explain: Set me a derivation problem on softmax.
- exercise → general: Another one, but harder this time.
- exercise → summarize: Create a homework sheet about n-gram smoothing.
- feedback → explain: Mark this please: the bigram probability is count(a b) / count(a).
- feedback → exercise: How did I do on this one? I answered B, because dropout is only used during training.
- feedback → explain: Please evaluate my attempt at the attention derivation below: the variance of q.k is d_k so we scale by sqrt(d_k).
- feedback → explain: I think the answer is that BERT is bidirectional and GPT is not. Am I missing something?
- feedback → explain: Correct my homework: precision = TP / (TP + FN).
- feedback → explain: What mark does this deserve? Stemming cuts suffixes while lemmatization returns the dictionary form.
- feedback → explain: Look over my proof and point out the mistakes: d/dx sigmoid(x) = sigmoid(x).
- feedback → explain: Could you give comments on my implementation of cosine similarity? return a @ b

**Limits.** The held-out requests were written for this test by the same author as the training templates, not collected from students, and all are in English. Accuracy on real student requests may be lower.

Reproduce: `python -m services.moe.router.train_router`
