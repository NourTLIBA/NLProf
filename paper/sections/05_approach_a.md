# Approach A: retrieval-augmented generation

_Draft, 1 January 2027, prepared from the code and the notebooks. Massa to check._

## Index

The course material is 21 PDF files: the lectures and the workshop slides. Exams and solutions are not indexed. The text is extracted page by page and cut into passages of 500 tokens, with 50 tokens in common between neighbours. This gives 210 passages, each with its file and page numbers.

## Search

Three ways of ranking the passages were compared on 50 questions whose relevant passage is known.

| Method | Recall@5 | MRR |
|---|---|---|
| BM25 (words in common) | 1.00 | 0.87 |
| BGE-M3 embeddings with FAISS | 0.86 | 0.71 |
| Both, combined by rank | 0.94 | 0.85 |

BM25 was best and is used in the service. The 50 questions were written from the text of the slides, so they share its vocabulary. This favours BM25, and real student questions will be harder for it.

## Answer

The five best passages go to the base model with the question and the instructions. The model cites a passage by its number, and the service turns the numbers into file and page. A citation of a passage that was not retrieved is treated as an error, and the answer is withheld.

## Corrections

The first version declined many questions that it could have answered. Three causes were found, and each was corrected.

1. **Answers without a citation were withheld.** They are now shown with a note that no course passage is cited and that the student should check the lectures.
2. **Answers were cut at 768 tokens**, often before the result of a calculation. The limit is now 2,048 tokens.
3. **The instructions told the model to decline** when the passages did not cover the question. It now answers from general knowledge of NLP in that case, without a citation. The instructions also ask it to use the numbers given in the question.

The first two corrections were measured on the 55 development questions, with the same grader for both versions:

| Version | Right | Declined |
|---|---|---|
| First version | 33 | 17 |
| After corrections 1 and 2 | 40 | 0 |

The third correction came after this measurement. Before the final run it was tried only on a processor without a GPU, with another 4-bit format and slightly different passages: 19 development questions and 12 safety prompts. Six of these questions were also answered with the old instructions on the same machine. Three went from wrong to right and none from right to wrong. Two earlier wordings were tried on four or five development questions and dropped. The final version, with all three corrections, got 41 of the 55 questions right, which is no measurable change from 40.

The first two corrections were partly prompted by results on the test questions. The evaluation section explains what this means for the comparison.

**What this changes.** The tutor is no longer limited to the course material. Of the 55 answers above, 20 cited no passage, and 10 of those were right, against 30 of the 35 that cited one. A missing citation is therefore a useful warning, and the website shows it. The note appears only when an answer has no citation at all: an answer that cites one passage can also contain statements that come from the model alone.
