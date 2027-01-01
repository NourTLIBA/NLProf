# eval

Evaluation harness and red-team set. Owner: Abderraouf (WBS 5, 6.3).

`run.py` asks one system the evaluation questions and marks the answers. `--task auto` sends no task, so that the router of the MoE chooses the expert.

`moe_run.py` does the whole MoE run on a GPU machine: answers, marks with the judge model, and a comparison with the saved RAG answers. Start it from `notebooks/MOE02_Test_Run.ipynb`.

`rag_run.py` does the same for the RAG: it rebuilds the course index from the lecture PDFs, answers, runs the red team (development split only), marks, and compares with the saved answers of the first run. Start it from `notebooks/RAG04_Test_Run.ipynb`.

`final_results.py` compares the marked answers of the two systems on the same questions and writes the tables and the figure of `results/final/`, which the paper includes.
