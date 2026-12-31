# Real answers of the MoE service

Model: `Qwen/Qwen3-0.6B`. Raw output, not corrected or selected.

## Expert: explainer

Task chosen by the router: **explain**. Time: 3.4 s.

**Student:** Explain why attention scores are divided by the square root of the key dimension.

**NLProf:**

The square root is needed to normalize the distribution of the key vector.

## Expert: explainer

Task chosen by the router: **explain**. Time: 11.6 s.

**Student:** Give me the key points of this passage:

Overfitting means that a model fits its training data too closely, noise included, and does poorly on new text. Regularisation adds a penalty on large weights. Dropout randomly switches off units during training. Early stopping ends training when the loss on held-out data stops falling.

**NLProf:**

- Overfitting: model fits training data too closely (noise included), poor on new text.

- Regularisation: adds a penalty on large weights.

- Dropout: randomly switches off units during training.

- Early stopping: ends training when the loss on held-out data stops falling.

## Expert: exercise

Task chosen by the router: **exercise**. Time: 58.2 s.

**Student:** Give me a medium theory exercise on n-gram language models.

**NLProf:**

A 10-gram language model has 5000 training sentences. Each sentence is split into 10 consecutive words. What is the expected number of 10-grams in the training corpus?

## Expert: feedback

Task chosen by the router: **feedback**. Time: 23.0 s.

**Student:** Grade my submission.
Question: What does recall measure in text classification?
My answer: Recall is the share of the predicted positives that are correct.

**NLProf:**

- **Correct answer with justification**: 0/1.0. Not answered. Expected: The model predicts a class for each document. The predicted class is not known. The predicted class is compared to the actual class.

**Total: 0/1.0**

This text answers a different question. Read the question again and start from what it asks.

## Expert: general

Task chosen by the router: **general**. Time: 4.7 s.

**Student:** Hi, what can you help me with?

**NLProf:**

I'm here to help! What can I assist you with?

## `/v1/exercises`

Status: 200.

```json
{
  "items": [
    {
      "id": "GEN-4328141d",
      "type": "theory",
      "topic_ids": [
        "T03"
      ],
      "difficulty": 2,
      "question_md": "A corpus of 1000 words has the following unigram counts: {a: 500, b: 300, c: 200}. What is the estimated probability of the word 'b' appearing in the next word after 'a'? (Use a smoothing method.)\n\nA. 0.6\nB. 0.4\nC. 0.3\nD. 0.5",
      "reference_answer_md": "**C. 0.3**\n\nThe smoothed count is $\\frac{300}{500 + 300} = 0.3$. It is multiplied by the probability of the next word being 'b'. The next word has 200 occurrences of 'b', so the total is $0.3 \\times 0.2 = 0.06$. This is the probability that 'b' comes after 'a'.",
      "rubric_id": "GEN-RUB-4328141d",
      "source": "generated",
      "rubric": {
        "rubric_id": "GEN-RUB-4328141d",
        "total_points": 1.0,
        "topic_ids": [
          "T03"
        ],
        "criteria": [
          {
            "id": "GEN-RUB-4328141d_c1",
            "name": "Selects the correct option",
            "points": 1.0,
            "criterion_type": "concept",
            "evaluation_method": "llm_semantic",
            "expected_elements": [
              "C. 0.3"
            ]
          }
        ],
        "question_type": "theory"
      }
    }
  ]
}
```
