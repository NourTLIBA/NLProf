# Putting the website online

The website is ready for [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud), which is free and reads the code from GitHub. It takes about ten minutes and needs a GitHub account with access to this repository.

## What works online

| Part | Online |
|---|---|
| Course exercises, multiple choice with one right answer | Yes, marked at once |
| Other exercises | Shown with the reference answer and the marking grid. No mark, because no judge model runs there |
| Dashboard and CSV export | Yes, with the instructor code |
| Quiz of 5 to 15 multiple choice questions | Yes, marked at the end |
| Chat and new exercises written by the AI | Saved answers of both tutors to practice questions, once they are in `results/final`. New answers only when a tutor is connected (step 4). It needs a GPU, which the free host does not have |

## Steps

1. Sign in on <https://share.streamlit.io> with GitHub, then choose *Create app* and *Deploy a public app from GitHub*.
2. Fill in: repository `NourTLIBA/NLProf`, branch `main`, main file `services/frontend/hosted/app.py`. In *Advanced settings* choose Python 3.12.
3. In the *Secrets* box of the same window, write your own code. Without it the dashboard stays closed.

   ```toml
   NLPROF_INSTRUCTOR_CODE = "a long code that you choose"
   ```

   Press *Deploy*. The first start takes a few minutes.
4. Optional, to connect a tutor: start the RAG or the MoE on a machine with a GPU, give it a public address with a tunnel, and add the address to the secrets. The chat appears after a restart of the app.

   ```toml
   NLPROF_RAG_URL = "https://address-of-the-rag"
   NLPROF_MOE_URL = "https://address-of-the-moe"
   ```

## Check after the first start

- *Services* in the sidebar shows the grader as running, and the tutors as "not on this site" or running.
- Exercises: type a test name, take an easy multiple choice question, answer it. A mark appears.
- Dashboard: asks for the code, then shows that mark.

## Limits

- **Marks are not kept for ever.** The host deletes the file with the marks when the app restarts or is updated, and an app that nobody visits goes to sleep. Export the CSV after each session.
- There are no accounts: anyone with the link can use the site under any name. Ask students for a nickname, not for their full name or student number.
- The tutors' services have no password. Close the tunnel after the session.
- The host allows about 2.7 GB of memory (documentation read on 31 December 2026), too little for a language model.

## The same site on this computer

```bash
pip install -r services/frontend/hosted/requirements.txt
streamlit run services/frontend/hosted/app.py
```

With Docker and more services, see [`services/frontend/README.md`](../services/frontend/README.md).
