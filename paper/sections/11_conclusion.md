# Conclusion

_Draft, 1 January 2027. Randa to check._

We built a tutor for one NLP course in two versions behind the same interface, with a grader, a website and a shared test. Our question was whether a small open model serves a course better when it looks up the material or when it is trained on the tasks of the course.

**The test does not give a winner.** Approach A answered 49 of 68 questions correctly and Approach B 48, by the marks of the automatic grader. On this test, we could not measure a gain in right answers from retrieval. A small gain or loss remains possible, because 68 questions cannot show it.

**The question about training stays open.** Two of our four trained experts were not good enough to use, and the test questions needed exactly these two tasks. What we learned is about the training itself: a few hundred rows with short reference answers lowered the loss without making the answers right.

**Retrieval has another use.** It lets a student check an answer against the slides, when the answer cites one. Only about a third of the answers did.

The next steps follow from these limits. People should mark the saved test answers, without knowing which system wrote them. The summariser and the exercise writer need a test of their own. The explainer needs training answers that show the full working. And a trial with students should measure what they learn, which no number in this paper does.
