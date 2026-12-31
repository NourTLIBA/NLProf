# Introduction

_Draft, 31 December 2026._

A course on Natural Language Processing asks students to move between two kinds of work. They derive formulas, such as the smoothed probability of a bigram or the gradient of a softmax, and they write and debug code that implements them. Many can do one and not see how it relates to the other. Closing that gap takes practice with quick, specific feedback, which is what a teacher with a full class has least time to give.

General chatbots answer at any hour, but they do not know what this course teaches, which notation it uses or how its instructors award marks. Field evidence also shows that the design of a tutor matters: in a randomised study with nearly a thousand high-school students, unrestricted access to a language model improved practice results but lowered later exam results, while a version with safeguards largely avoided the loss [1]. In a university physics course, a tutor built around teaching practice led to larger gains than an active-learning class [2].

This project builds NLProf, a tutor for one NLP course. It explains concepts, summarises lectures, writes exercises, marks answers against a marking grid, and shows instructors where students lose points. Its central technical question is how to adapt a small open model to a course:

> With the same 4-billion-parameter base model, does a tutor work better when it **looks up** the course material (retrieval-augmented generation, Approach A) or when it has been **trained** on the course tasks (one LoRA expert per task behind a router, Approach B)?

Both approaches sit behind the same interface and are evaluated on the same frozen test questions, so the comparison is not affected by the website, the grader or the evaluation code.

The project delivers:

1. a set of 383 course questions with reference answers and marking grids, divided into 260 for training, 55 for development and 68 for a frozen test, and 45 further quiz questions used for training and practice;
2. an open implementation of both approaches behind one HTTP contract;
3. a grader that marks theory against a grid, runs code in an isolated container and compares submissions to detect copying;
4. a website for students and instructors;
5. an evaluation program that gives accuracy, citation, grading agreement and safety results.

The effect on what students learn has not been measured. That would need a trial with real students over time, and this paper makes no claim about it.
