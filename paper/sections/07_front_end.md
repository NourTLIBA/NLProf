# The website

_Draft, 31 December 2026._

Students and instructors use one website, written with Streamlit. Besides a home page that explains the two tutors, it has four pages.

**Chat.** The student asks one tutor, or both at the same time, and then sees the two answers side by side. Each tutor receives its own earlier answers as history. The student also chooses a level, and optionally the task. Answers show formulas and highlighted code, with the document and pages of each source and the name of the expert. Python code in an answer goes through the static checks of the grader, and the page warns when it contains a dangerous call. Text from a model is displayed as text; HTML in it is not executed.

**Exercises.** The student takes a question of the course or asks for a new one, answers it, and receives a score with a comment for each criterion. Test questions are never offered. The reference answer appears only after an answer has been sent. When an answer cannot be marked, for example because no judge model is running, the page says so, shows the marking grid for self-assessment and records no mark. The next exercise is suggested by a simple rule: the topic with the lowest recent marks, one level harder above 80% and one level easier below 50%.

**Quiz.** The student chooses topics, types and a difficulty, and receives 5, 10 or 15 course questions. All answers are sent together and marked at the end, with the details of each question. An empty answer counts as wrong. An answer that could not be marked does not count, and the page says so.

**Dashboard.** Instructors see the average mark by topic and by student, the questions where most points are lost, the pairs of answers to check for copying, and all marks, which they can export. An access code can protect the page.

The site can also run on a free host without a GPU. There the grader starts with the website, multiple choice questions are marked, and the chat answers only when a tutor on another machine is connected. Otherwise the page shows answers that both tutors gave to development questions, next to each other, with their marks.

The site has no user accounts: students type their own name. It is suited to practice and not to official marks. It has not been tried with students yet.
