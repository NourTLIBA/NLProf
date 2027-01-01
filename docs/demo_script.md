# Demo script (10 minutes)

Start everything 15 minutes before and ask one question, because the first answer is slow. Keep the screenshots of [`docs/screenshots/`](screenshots/) open in case something fails.

| Minute | Who | What to show | What to say |
|---|---|---|---|
| 0:00 | Randa | Home page | The problem: theory and code are hard to connect, and feedback comes late. The question: is it better to look up the course or to train on it? |
| 1:00 | Abderraouf | One question with its marking grid | 383 questions in three parts. The 68 test questions are frozen and never shown on the website. |
| 2:00 | Massa | Chat, *Both, side by side*: "Why are attention scores divided by the square root of the key dimension?" | Open the sources. The tutor cites the slides. When the slides do not cover a question, it answers from general knowledge and a note says so. |
| 3:30 | Nour | The MoE answer next to it, then "Give me an exercise on tokenization" | The router chooses the expert, whose name is under the answer. |
| 5:00 | Randa | Exercises: a multiple choice question, answered wrong on purpose, then a new one | Score, comment, reference answer, and the next exercise that the site suggests. |
| 6:30 | Cylia | A theory answer, then a dangerous line of code (`os.system`) | Marks for each criterion. Student code runs in a container without network. The check reports the dangerous call. |
| 8:00 | Randa | A short quiz, then the dashboard | Several questions marked at once. Average by topic and by student, where points are lost, export. |
| 8:45 | Abderraouf | Table of results | RAG 49 and MoE 48 of 68: no winner. The MoE answers came from the untrained base model, so this shows what retrieval adds, not what training adds. The automatic grader is probably too generous. |
| 9:30 | Nour | Last slide | What is missing: no trial with students, small training sets, English only. |

## Before the demo

- [ ] RAG service running on a GPU, `/health` answers
- [ ] MoE service running with its adapters; an exercise shows "exercise" under it. Explanations show "explainer (base model)", which is the setup we chose
- [ ] Grader running with a judge model and with Docker
- [ ] `python tools/smoke_test.py --timeout 600` prints PASS
- [ ] New gradebook file with a few prepared marks from the team, so the dashboard is not empty

## If something fails

- No GPU at all: run `services/frontend/hosted/app.py`. The chat page then shows saved answers of both tutors.
- A service is offline: the website says which one. Use the other tutor and show the screenshot.
- No judge model: use multiple choice questions, which are marked without one.
- An exercise is not generated: use a course question.
