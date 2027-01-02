# services/frontend

The website: chat, exercises, quiz and instructor dashboard (WBS 7). Streamlit.

```bash
pip install -r services/frontend/requirements.txt
streamlit run services/frontend/app.py          # from the repository root, http://localhost:8501
pytest services/frontend

docker compose --profile frontend up --build    # website with test servers
docker compose -f docker-compose.yml -f docker-compose.real.yml --profile frontend up --build   # real MoE and grader
```

| Page | What it does |
|---|---|
| Home | What the site offers, how the two tutors differ, and their test results once `results/final/test.json` exists. |
| Chat | Sends the question to the RAG, to the MoE, or to both and shows the answers side by side. Without a connected tutor it shows the saved answers of both (`results/final/dev_answers.jsonl`): 46 of the 55 development questions. The other nine are left out because an answer quotes a slide, and the slides may not be published. Shows Markdown, formulas, code, the sources and the expert that answered. Python code in an answer goes through the safety check of the grader (`/v1/verify`) and a warning is shown when it is dangerous. |
| Exercises | Takes a course question (train, dev and quiz questions, never the frozen test questions) or asks the MoE for a new one. Sends the answer to the grader and shows score, criteria and feedback. Suggests the next topic and difficulty from the student's last marks. |
| Quiz | 5, 10 or 15 course questions on chosen topics, marked together at the end. Empty answers count as wrong, answers that could not be marked do not count. |
| Dashboard | Average mark by topic, one line for each student, questions where points are lost, plagiarism flags, all marks, CSV export. |

| File | Role |
|---|---|
| `api.py` | HTTP calls; every failure becomes a clear message |
| `bank.py` | Course questions and the body of a grading request |
| `gradebook.py` | Saved marks (SQLite), statistics, suggested next exercise |
| `render.py` | Prepares a model answer for display; HTML from a model is never executed |

To put it online, see [`docs/hosting.md`](../../docs/hosting.md): `hosted/app.py` starts the website and the grader together.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `NLPROF_RAG_URL`, `NLPROF_MOE_URL`, `NLPROF_GRADER_URL` | ports 8001, 8002, 8003 of this computer | Service addresses. Empty: the site does not offer this service |
| `NLPROF_GRADEBOOK` | `gradebook.db` | File with the marks |
| `NLPROF_INSTRUCTOR_CODE` | not set | Code asked before the dashboard opens. Without it the dashboard is open to everyone |
| `NLPROF_PUBLIC` | not set | Set by `hosted/app.py`: the dashboard stays closed as long as there is no instructor code |
| `NLPROF_TIMEZONE` | `Africa/Algiers` | Time zone of the dashboard |
| `NLPROF_TIMEOUT_SECONDS` | 300 | Longest wait for one answer |

## Limits

- Students type their own name; there is no login. Use it for practice, not for official marks.
- Without a language model judge (`NLPROF_LLM_PROVIDER=ollama` on the grader) only multiple choice questions with one right answer are marked. For the others the student sees the reference answer and the marking grid, and no mark is saved.
- Code exercises are marked only when the grader can use Docker for its sandbox.
- The suggested exercise follows a simple rule (80% or more: harder, under 50%: easier). It has not been tested with students.
