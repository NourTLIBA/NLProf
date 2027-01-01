# Discussion, limitations and ethics

_Draft, 1 January 2027. Cylia to check._

**Retrieval did not raise the score.** Both approaches got almost the same number of test questions right. Many of these questions ask for a calculation from numbers in the question, for which a slide helps little. This is our explanation and not something we tested. What retrieval does give is a source that a student can open, in about a third of the answers.

**Small data limits small experts.** Each expert was trained on 200 to 320 rows. The loss fell for all four, and two of the four still gave mostly wrong answers in a first check. Measuring only the loss would have hidden this. Reading even three answers for each expert changed what we put in the service.

**Marks are the weak link.** The grader is good enough for practice, where a student can compare the mark with the reference answer. It is not good enough to replace an instructor, and the scores in this paper inherit its errors.

**Limits of the evaluation.** The test has 68 questions from one course in English, and it was not fully blind. The safety set has 20 prompts. The router was tuned on the same 100 requests that are used to report its accuracy. No study with students was held, so we do not know whether the tutor helps them learn, and whether they find its explanations useful.

**Risks for students.** Both tutors can give wrong answers with confidence. Approach A warns when it cites nothing, but a cited answer can also be wrong. Approach B has no sources at all. A student who trusts the tutor without checking may learn errors, and a student who only asks for solutions may learn less. For this reason the website shows the reference answer only after an attempt.

**Fairness and privacy.** Similarity between two answers is not proof of copying, so a flag never changes a mark. The website stores the name that a student types and the marks, not the answers. It has no accounts and should not be used for official marks. No work of real students was used to train or test the system.

**Course material.** The lecture slides are not published with the code. The index is built from copies that the team holds.
