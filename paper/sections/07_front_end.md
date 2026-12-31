# The website

_Draft, 31 December 2026._

Students and instructors use one website with three pages, written with Streamlit.

**Chat.** The student chooses the tutor (retrieval or experts), a level, and optionally the task. Answers show formulas and highlighted code, with the document and page of each source and the name of the expert. Python code in an answer goes through the static checks of the grader, and the page warns when it contains a dangerous call. Text from a model is displayed as text; HTML in it is not executed.

**Exercises.** The student takes a question of the course or asks for a new one, answers it, and receives a score with a comment for each criterion. Test questions are never offered. The reference answer appears only after an answer has been sent. When an answer cannot be marked, for example because no judge model is running, the page says so, shows the marking grid for self-assessment and records no mark. The next exercise is suggested by a simple rule: the topic with the lowest recent marks, one level harder above 80% and one level easier below 50%.

**Dashboard.** Instructors see the average mark by topic, the criteria where most points are lost, the pairs of answers to check for copying, and all marks, which they can export. An access code can protect the page.

The site can also run on a free host without a GPU. There the grader starts with the website, multiple choice questions are marked, and the chat appears only when a tutor on another machine is connected.

The site has no user accounts: students type their own name. It is suited to practice and not to official marks. It has not been tried with students yet.
