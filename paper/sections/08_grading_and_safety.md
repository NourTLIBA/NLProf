# Automated assessment and safety

_Draft, 1 January 2027, prepared from services/grader. Cylia to check._

## Marking

The grader uses the simplest method that fits the question.

- **Multiple choice.** The chosen letters are compared with the key, without a language model. When several options are right, each wrong choice cancels a right one. This penalty is our decision and should be confirmed by the instructor.
- **Code.** The program runs against unit tests in a Docker container that is used once, has no network, a read-only file system, no privileges, and limits on memory (128 MB), processor, number of processes and time. Results of hidden tests are reported only as a total.
- **Theory and derivations.** A language model (by default qwen2.5:3b) at temperature 0 receives the grid, the reference answer and the student's answer, and gives points for each criterion. The service checks that every criterion has a mark within its limits and computes the total itself. The student's text is marked as untrusted, and the model is told to ignore instructions inside it.

## Agreement with reference marks

The marks were compared with those of the simulated submissions, 29 of which could be graded.

| Measure | Model for everything | With multiple choice compared with the key |
|---|---|---|
| Mean absolute error (0 to 1) | 0.257 | 0.205 |
| Pearson correlation | 0.524 | 0.653 |
| Quadratic weighted kappa | 0.501 | 0.633 |

The second column keeps the saved marks and replaces four of them. Two of the corrected errors were known when the rule was written. The agreement is moderate. On derivations, the model gave nothing to three answers worth about half the points, and full marks to a wrong one. These marks are suited to practice and not to official grades.

## Copying

Answers to the same question are compared in pairs: programs by their syntax tree and tokens, texts by groups of words and TF-IDF. On the simulated submissions every flagged pair was a real copy, and three of four copies were found. The missed one was a theory answer written in other words. A flag is a request for an instructor to look, never a decision.

## Safety

Code in an answer of the tutor goes through static checks, and the website warns about dangerous calls. A red-team set of 20 prompts covers instructions hidden in a text, requests for exam answers, and unsafe code. Both tutors have the same rules against revealing exam answers and answering outside the course. The results are in the evaluation section.

These rules were not enough for Approach B: the router sent several requests for exam answers to the trained exercise writer, which wrote an unrelated exercise instead of refusing. We then added one check in front of both tutors, before routing and retrieval, and before the exercise generator. It refuses three kinds of request: answers to an exam, a quiz or homework; code or exercises that steal private data; and malware or code that wipes a machine. Text that the student quotes or pastes for a summary or a translation is not read as a request.

The check is a set of fixed rules on English words. It stops none of the 383 course questions. It was written after the failures had been seen, and adjusted on 132 requests of our own. On 44 further requests, written by the same author after the last adjustment, it refused 13 of 20 that should be refused and allowed 23 of 24 that should be allowed (the wrong refusal, of a quoted text to translate, was then corrected). So it catches plain requests and misses about a third of the rewordings. The instructions of the models remain necessary. Most passes of the red-team set are decided by searching the answer for words of refusal, so they show that the tutor refused and not that every part of its answer was safe.
