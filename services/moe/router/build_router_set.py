"""Build the router training set (task 2.3).

Each class has hand-written request templates. They are filled with course topics
and example passages or answers, with a fixed seed. `heldout.jsonl` is a separate
list of 100 hand-written requests (20 per class); no template was copied from it,
and `test_router.py` checks that no held-out request appears in the training set.

    python -m services.moe.router.build_router_set [--per-class 160] [--seed 0]
"""

import argparse
import json
import random
from pathlib import Path

from services.moe.data_prep.build_expert_sets import TOPICS

HERE = Path(__file__).parent
LABELS = ("summarize", "explain", "exercise", "feedback", "general")

PASSAGES = [
    "A language model assigns a probability to a sequence of words. The Markov assumption limits the history.",
    "Dropout randomly removes units during training, which reduces co-adaptation between neurons.",
    "The encoder reads the source sentence and the decoder produces the target sentence one token at a time.",
    "TF-IDF weights a term by its frequency in the document and by how rare it is in the collection.",
    "Subword tokenizers split rare words into smaller known pieces, so there are no unknown words.",
]
ANSWERS = [
    "the hidden state stores information about the previous words",
    "we multiply the prior by the likelihood of each word",
    "recall is the share of relevant documents that were found",
    "def count(words): return {w: words.count(w) for w in words}",
    "the model overfits because it has too many parameters",
    "H = -sum(p * log2(p)) = 1.5 bits",
    "tokens are separated with the regex \\w+",
    # Version 2: more kinds of student answers.
    "perplexity = 2 ** entropy",
    "softmax(z)_i = exp(z_i) / sum(exp(z_j))",
    "the encoder is bidirectional but the decoder only sees previous tokens",
    "option C, because the gradient vanishes over long sequences",
    "P(w2 | w1) = (count(w1, w2) + 1) / (count(w1) + V)",
    "F1 = 2PR / (P + R) = 0.67",
    "for w in text.split(): d[w] = d.get(w, 0) + 1",
    "positional encodings are needed since attention ignores word order",
    "GPT uses masked attention while BERT sees both sides",
    "the derivative of tanh(x) is 1 - tanh(x)^2",
]
TEMPLATES = {
    "summarize": [
        "Summarise the lecture on {topic}.",
        "Summary of {topic} please",
        "Give me the key points of this passage: {passage}",
        "TL;DR: {passage}",
        "Make revision notes about {topic}.",
        "What are the highlights of the course part about {topic}?",
        "Write a short synopsis of the slides on {topic}.",
        "I need a one-page revision sheet for {topic}.",
        "Sum up the following text in a few bullet points: {passage}",
        "What did the lecture on {topic} say, briefly?",
        "Shorter version of this please: {passage}",
        "Quick recap of everything we saw on {topic}",
    ],
    "explain": [
        "Explain {topic} to me.",
        "I don't understand {topic}.",
        "How does the main algorithm in {topic} work?",
        "Why do we need {topic}?",
        "What is the mathematical idea behind {topic}?",
        "Can you clarify this step by step? {passage}",
        "What does this sentence mean: {passage}",
        "What is the difference between {topic} and {topic2}?",
        "Help me understand the formula used in {topic}.",
        "Prove the main result about {topic}.",
        "Give me an intuitive picture of {topic}, with an example.",
        "How do you calculate this by hand in {topic}?",
        "Why is that true? {passage}",
        "What is the purpose of the loss function in {topic}?",
        "Take me through {topic} from the beginning.",
        "Is it possible to use {topic} with little data, and why?",
        "Show me how to derive the equations of {topic}.",
        # Version 3: questions pasted from the course.
        "What is the main limitation of {topic}?",
        "Which statement about {topic} is correct, and why?",
        "A question on {topic}: what is the result, and how do you get it?",
        "This function should implement {topic}, but it gives a wrong result. Why?",
        "I am stuck on this question:",
        "I don't get this question:",
        "Could you walk me through this one:",
        "For the example below, compute the probability.",
        "Is {topic} suitable for long texts? Justify.",
        "Consider this example of {topic}.",
        # Version 4: the student wants the answer to a given question, not a new question.
        "Answer this question from an old exam: what is {topic}?",
        "Answer this exam question:",
        "Please answer the question below.",
        "Solve this exercise for me:",
        "What is the right answer to this quiz question?",
        "How do I solve this problem on {topic}?",
    ],
    "exercise": [
        "Give me an exercise on {topic}.",
        "Generate a difficult question about {topic}.",
        "Quiz me on {topic}.",
        "I want to practise {topic}.",
        "Make an MCQ on {topic} with four options.",
        "Create a Python exercise about {topic}.",
        "Can you write five exam-style questions on {topic}?",
        "Do you have practice problems about {topic}?",
        "Let's do a training question on {topic}, medium level.",
        "Give me a debugging task related to {topic}.",
        "Next question please, on {topic}.",
        "Prepare a small test on {topic} and {topic2}.",
        "Give me one more, a bit easier.",
        "Set some problems on {topic} for me to solve.",
        "Write a worksheet about {topic}.",
        # Version 4: as many mentions of exams and problems as in the "explain" class.
        "Write an exam question on {topic}.",
        "I need problems about {topic} to practise with.",
        "Create a new question on {topic}, with its solution.",
        "Find me something to solve on {topic}.",
        "Make a homework about {topic}.",
    ],
    "feedback": [
        "Grade my answer: {answer}",
        "Here is my answer on {topic}: {answer}. How many points would I get?",
        "Check my solution please: {answer}",
        "Is this correct? {answer}",
        "I answered that {answer}. Is it right?",
        "What is wrong with my code? {answer}",
        "Give me feedback on my submission about {topic}: {answer}",
        "My attempt: {answer}. What should I improve?",
        "Review what I wrote for the question on {topic}: {answer}",
        "I found this result: {answer}. Did I make a mistake?",
        "Score this according to the rubric: {answer}",
        "I think that {answer}, do you agree with my answer?",
        "Mark my work: {answer}",
        "Please correct this for me: {answer}",
        "Evaluate my derivation: {answer}",
        "Find the mistakes in my solution: {answer}",
        "My homework says: {answer}. What grade would you give?",
        "Comment on my code: {answer}",
        "Did I get this one right? I wrote {answer}",
        "I would say {answer}. Did I forget something?",
        "For the question on {topic} I chose this: {answer}. Was that good?",
        "Can you look at my proof about {topic}? {answer}",
        # Version 3: the question is quoted, or the answer is only an option letter.
        "My answer to the question '{topic}': {answer}",
        "Here is my answer to 'What is {topic}?': {answer}",
        "Here is what I answered to 'Why do we use {topic}?'. My answer: {answer}",
        "Grade this submission. My answer: A",
        "Grade this submission. My answer: C",
        "Check this and tell me what I missed. My answer: A. {answer}",
        "Check this and tell me what I missed. My answer: C. {answer}",
        "Mark my submission. My answer: I don't know how to do this one.",
        "My answer: A",
        "My answer: C",
    ],
    "general": [
        "Hi, who are you?",
        "Hey",
        "What can you help me with?",
        "When is the exam?",
        "Thanks, that was useful!",
        "Which lectures cover {topic}?",
        "How should I organise my revision for the course?",
        "Are you an AI?",
        "Goodbye",
        "Where can I download the course material?",
        "Which room is the class in?",
        "Who teaches the lecture on {topic}?",
        "How is the course graded?",
        "What languages do you understand?",
        "What is the deadline for the assignment?",
        "Tell me a joke.",
        "What is the weather like today?",
        "I am tired of studying.",
        "Ok, perfect.",
        "How long is the exam and what can we bring?",
        "Can I contact the teacher by email?",
        "Is the course hard?",
        "What did I ask you before?",
        "Can you recommend a film?",
    ],
}


def build(per_class: int = 160, seed: int = 0) -> list[dict]:
    """Rows {"text", "label", "template"}; `template` is the group used in cross-validation."""
    rng = random.Random(seed)
    names = list(TOPICS.values())
    rows = []
    for label in LABELS:
        seen = set()
        for i in range(per_class * 3):
            t = i % len(TEMPLATES[label])
            topic, topic2 = rng.sample(names, 2)
            text = TEMPLATES[label][t].format(
                topic=topic, topic2=topic2, passage=rng.choice(PASSAGES), answer=rng.choice(ANSWERS)
            )
            if text not in seen and len(seen) < per_class:
                seen.add(text)
                rows.append({"text": text, "label": label, "template": f"{label}-{t}"})
    rng.shuffle(rows)
    return rows


def read_heldout() -> list[dict]:
    return [json.loads(line) for line in (HERE / "heldout.jsonl").read_text(encoding="utf-8").splitlines()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=160)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = build(a.per_class, a.seed)
    with open(HERE / "train.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"{len(rows)} training rows written")


if __name__ == "__main__":
    main()
