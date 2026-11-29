"""Build the NLProf knowledge graph (graph.json + INDEX.md) from a curated resource list.

Run:  python tools/build_graph.py   -> writes docs/knowledge-graph/{graph.json,INDEX.md}
Add a resource: append to RESOURCES with (id, title, drive_id, folder, kind, [topic ids], note).
"""
import json, os
from collections import defaultdict

DRIVE_ROOT = "https://drive.google.com/drive/folders/1q2rIwdL0wHrRGLMCzxO_wrvy-XjgxgLG"
F = lambda i: f"https://drive.google.com/file/d/{i}/view"
D = lambda i: f"https://drive.google.com/drive/folders/{i}"

PROJECT = {
    "id": "P", "title": "NLProf: Adaptive learning system for the NLP course",
    "deadline": "2027-01-02T23:59:00 (Google Classroom, no late submissions)",
    "grading": {"paper": 0.40, "code_and_notebook": 0.10, "demo_and_qa": 0.50},
    "deliverables": ["Scientific paper (course template)", "Explained Jupyter/Python notebooks + code",
                     "Compressed archive (report + code)", "Live demo + individual Q&A"],
    "directives": ["Team leader elected", "Periodic meetings with minutes (present/absent, agenda, decisions, tasks)",
                   "Individual marks depend on contribution and Q&A"],
}

COMPONENTS = {
    "C1": "Data collection & curation (slides, papers, notebooks, Q&A dataset)",
    "C2": "LLM adaptation & fine-tuning (content, code, reasoning)",
    "C3": "Interactive app (chatbot w/ LaTeX+code, quiz/exam generator, evaluator, instructor dashboard)",
    "C4": "Safety & trust (verification, secure code, plagiarism, marking-scheme alignment)",
    "C5": "System evaluation (grading consistency vs experts, retention, helpfulness)",
}

APPROACHES = {
    "A1": "Classical RAG pipeline (chunk -> embed -> retrieve -> generate)",
    "A2": "MoE with task-level routers (route request to summarizer / explainer / exercise-gen / grader experts)",
}

TOPICS = {
    "T01": "Intro to NLP & text processing", "T02": "Regex, tokenization, edit distance, BPE",
    "T03": "N-gram language models", "T04": "Text classification (Naive Bayes, logistic regression)",
    "T05": "Vector semantics & embeddings", "T06": "Neural networks & backprop",
    "T07": "RNNs / LSTMs", "T08": "Transformers & attention", "T09": "LLMs & pretraining",
    "T10": "Masked LMs (BERT)", "T11": "QA, IR & RAG", "T12": "Parsing (constituency, dependency)",
    "T13": "Fine-tuning, PEFT (LoRA), instruction tuning, RLHF", "T14": "Evaluation of NLP systems",
    "T15": "Mixture of Experts", "T16": "LLMs in education", "T17": "Agents & tool use",
    "T18": "Interpretability", "T19": "Deployment (API, front-end)", "T20": "Exam / quiz bank (Q&A pairs)",
}
TOPIC_TO_COMPONENT = {  # which components rely most on each topic
    "T11": ["C1", "C2", "C3"], "T13": ["C2"], "T15": ["C2"], "T16": ["C3", "C5"], "T14": ["C5"],
    "T20": ["C1", "C3", "C4", "C5"], "T19": ["C3"], "T17": ["C3"], "T05": ["C1"],
}
TOPIC_TO_APPROACH = {"T11": ["A1"], "T05": ["A1"], "T15": ["A2"], "T13": ["A2"], "T17": ["A2"]}

FOLDERS = {
    "books": ("Books", "1Xg_qwfXbo241rZdX_R1ECjPr15w1m8Gq"),
    "slides": ("Lectures_slides (course chapters + Modern NLP workshop decks)", "1Os6kRjkwxW2FWpRIM0XRQ0_z0yaDwwdk"),
    "cs224n": ("cs224n_slides/cs224n_slides (Stanford CS224N 2025)", "1tj8n_mgUXbDsMgrsTLpn3gSNgtQEwxoW"),
    "extexams": ("cs224n_slides/exams (external exams w/ solutions)", "1_Oala-kssXGstcZcuIJQZZ1xptAEstds"),
    "exams": ("Exams (course exams & quizzes)", "1wXRvs4jGRxql98TxvjGI4GIfy68u5Gr1"),
    "papers": ("Research_papers", "1javdfjh289zmcJQgcP8ViwARbDEsYi3p"),
    "tuto": ("Tutorial_exercises", "13JfC5p6UOHHLynK6AcdYyNYOD4nTtha2"),
    "code": ("Code_&_notebooks", "1TNxfLf_UIWPs6e1qIQrt7-3SsdhhtP70"),
    "karpathy": ("Code_&_notebooks/Karpathy-Neural-Networks-Zero-to-Hero", "1rFqa7WczMRgm_22_2TG-3Prd_jm1HXRM"),
    "hf": ("Code_&_notebooks/huggin_face_notebooks", "1qZlvpuZmv_xxJZg2ay2kmzJNHQ5vXsTI"),
}

# (id, title, drive_id, folder, kind, topics, note)   kind: file | folder
RESOURCES = [
    # --- Course lecture slides (Jurafsky & Martin SLP3 based) ---
    ("L01", "Ch01 Introduction TALN", "1Pp7JyguOVqCi4YTbXIugE0nO3Z2gIKZX", "slides", "file", ["T01"], "course lecture"),
    ("L02", "Ch02 Regex, Tokenization, Edit Distance (parts 1-2)", "1YMfXZNZVuLVi-OOL8k6cwbNW5EjfI4wJ", "slides", "file", ["T02"], "course lecture"),
    ("L03", "Ch03 Language Modeling", "1QRMJMdW0jZ97MvEOL7GwriCBpETtIWdd", "slides", "file", ["T03"], "course lecture"),
    ("L04", "Ch04 Naive Bayes, Text Classification, Sentiment", "1jz6ug7deAv7zGIAgIEi3bjHMlbmzTZ5-", "slides", "file", ["T04"], "course lecture"),
    ("L04b", "slp04 (Naive Bayes & sentiment, with HW1 grading notes)", "1p7sGaYhnhpa5I2c08b5PpCZj5e2IVJ8E", "slides", "file", ["T04", "T03"], "contains a real marking-penalty example (useful for grader rubric)"),
    ("L05", "Ch05 Logistic Regression", "1_As4PyGwBsEDNAo4saK5pKxYwFjRgZP6", "slides", "file", ["T04"], "course lecture"),
    ("L06", "Ch06 Vector Semantics & Embeddings", "1e6JiDIM6qh8cpdW4RlgbDMMV3OJXAgyo", "slides", "file", ["T05"], "course lecture"),
    ("L07", "Ch07 Neural Networks", "1M6jvYG9UMPyOpXgBbVer5ysA2SXYN9Wv", "slides", "file", ["T06"], "course lecture"),
    ("L08", "Ch08 RNNs & LSTMs", "1TBknbit0J74_DPMrXxPXVA670odRSjUA", "slides", "file", ["T07"], "course lecture"),
    ("L09", "Ch09 The Transformer", "1ishCvV1f0r0hNsArxfteZ2YQYxpbujhf", "slides", "file", ["T08"], "course lecture"),
    ("L10", "Ch10 Large Language Models", "1hRv2NET1JuS-NVFEgBiQIQmt9D-lxZNu", "slides", "file", ["T09"], "course lecture"),
    ("L11", "Ch11 Masked Language Models", "1ZFCBvUAd3syUNjXZa4ViM0NsZFrOH_iU", "slides", "file", ["T10"], "course lecture"),
    ("L14", "Ch14 Question Answering, IR and RAG", "1eQO0urV3g5bb5bY0mggz-2fW78W0t3uo", "slides", "file", ["T11"], "core reference for approach A1"),
    ("L18", "Ch18 CFGs & Constituency Parsing", "1yY494lBFxHZrTCUG6_8AG4i4xkROnidf", "slides", "file", ["T12"], "course lecture"),
    ("L19", "Ch19 Dependency Parsing", "1b9plytzAzoea2nzO7UmkYacRZl-BI39e", "slides", "file", ["T12"], "course lecture"),
    # --- Modern NLP workshop (Gazagnes) decks + solutions ---
    ("W11", "Modern NLP D1 AM: intro, tools, Python strings", "1CCDC36VUPbnXEPzkmzvzYUNPJfSvuG9V", "slides", "file", ["T01"], "workshop deck"),
    ("W12", "Modern NLP D1 PM: ML 101, text processing", "1kqeX3u-eNdwjuDj248XDFEpo8LwhQ4LO", "slides", "file", ["T01", "T05"], "workshop deck"),
    ("W11s", "011-02 Python basics (solution)", "1FZnQbvoGG-EmIOKwBkOR7KBCZ2TvFZQj", "slides", "file", ["T01"], "exercise solution"),
    ("W12s", "012-03 NLP text processing (solution)", "192N_1tj-pvJ1gfsKO2290Mcv61D1S1x0", "slides", "file", ["T01", "T02"], "exercise solution"),
    ("W21", "Modern NLP D2 AM: deep learning, embeddings", "1vgvNaPbma6e4NZP8TD5ATfHJtshCVspG", "slides", "file", ["T05", "T06"], "workshop deck"),
    ("W21s", "021-02 NLP embedding (solution)", "1evUqbNh96wRxXRDLVoGn3Zt2SLOWWKx_", "slides", "file", ["T05"], "exercise solution"),
    ("W22", "Modern NLP D2 PM: FastAPI back-end, Streamlit front-end", "1mamRU9audEhuj7PBSm9mtJydxWcVj-QG", "slides", "file", ["T19"], "useful template for app services"),
    ("W32", "Modern NLP D3 PM: pretrained transformers, fine-tuning", "1Wp4pC8rQ3iu8Bp7krKoptff7sAJiyIeA", "slides", "file", ["T09", "T13"], "workshop deck"),
    ("W32s", "032-02 Pretrained models (solution)", "140SG_o7ktDmnt0V1GsReuno6hhVJYo60", "slides", "file", ["T09"], "exercise solution"),
    ("W42", "Modern NLP D4 PM: LLMs, ChatGPT, ecosystem, agents", "1IGjncUXoQE4fxBgRpep1pQ5iFkH5VPSP", "slides", "file", ["T09", "T17"], "workshop deck"),
    ("W51", "Modern NLP D5 AM: evaluation test & project conditions", "1EGpoXE9TE4iBqdTlnUtn9T4zLKGH3zSA", "slides", "file", ["T14"], "workshop deck"),
    # --- Stanford CS224N 2025 ---
    ("S01", "CS224N L01 Word vectors 1", "1filvi3xjXb4tD8nFj-3ft5ERpM8I_4F5", "cs224n", "file", ["T05"], ""),
    ("S02", "CS224N L02 Word vectors 2", "19pz63rwUST3St9X-4wtaS8z4O_yMNoDG", "cs224n", "file", ["T05"], ""),
    ("S03", "CS224N L03 Neural nets", "1KpZxHtMtMGnU5hOyKfBr3C0ag5sgnn0S", "cs224n", "file", ["T06"], ""),
    ("S04", "CS224N L04 Dependency parsing", "1chizp-NZNyDTy_-mQbJnmGr9yQtrYL5F", "cs224n", "file", ["T12"], ""),
    ("S05", "CS224N L05 RNN LM", "1nUeDk6XxvIhWiWluIKMTe8LYJoR0eaMK", "cs224n", "file", ["T07", "T03"], ""),
    ("S06", "CS224N L06 Fancy RNNs", "1Zr4FDzVFHKhNp8OuZ6g8Hfsjh9PIx-mZ", "cs224n", "file", ["T07"], ""),
    ("S07", "CS224N L07 Final project", "1hHbmMQGzupnZZEaFKYIiibjE37l1g-CR", "cs224n", "file", ["T14"], "project methodology tips"),
    ("S08", "CS224N L08 Transformers", "1XMyhirX9m7oqBqWnc8guWt-AadcLImPh", "cs224n", "file", ["T08"], ""),
    ("S09", "CS224N L09 Pretraining", "1PzhP197BAVM3yO2Ym_Npth0grxKDKMVe", "cs224n", "file", ["T09", "T10"], ""),
    ("S10", "CS224N L10 Instruction tuning & RLHF", "1FLvZtHbeFHfkJKo1XdWc8QJdNXwrx4yh", "cs224n", "file", ["T13"], ""),
    ("S11", "CS224N L11 Adaptation", "1J7q6VbQJ6MeSyq4c4SsFbXd4Z8hEnPtf", "cs224n", "file", ["T13"], "PEFT / LoRA background for C2"),
    ("S12", "CS224N L12 Evaluation", "1iEgJx7L9NeAtr2tLzAFnulsvIQnnvwJl", "cs224n", "file", ["T14"], "metrics for C5"),
    ("S13", "CS224N L13 QA", "1ke2HPqKTa-wSxLcleCAvyp7QcDox0_9a", "cs224n", "file", ["T11"], ""),
    ("S14", "CS224N guest lecture: interpretability", "10cSn6TuaS2QpJHxx8uTMwxf_fkoHGtwM", "cs224n", "file", ["T18"], ""),
    # --- Exams & quizzes (gold Q&A for C1/C3/C5) ---
    ("E01", "NLP all previous exams", "1hhkIRV1VcCUTINwfGC5IIQR7mcNvAHjZ", "exams", "file", ["T20"], "seed for problem-solution dataset"),
    ("E02", "NLP quiz", "16RYP1JscPL3_8-REVT1RPK0yk0AkXbcc", "exams", "file", ["T20"], ""),
    ("E03", "NLP midterm exam with answers", "1se2DlDp_QUzJP-vmoNTFGVFodihaAygj", "exams", "file", ["T20"], "gold answers -> grader eval"),
    ("E04", "Quiz questions with answers", "1hTYGSrQGUmLD-Agr5a1_HBlqWQ8lRAEF", "exams", "file", ["T20"], "gold answers -> grader eval"),
    ("E05", "NLP final exam with answers (22 Jan 2024)", "1ndzV_HqTXxuMfxCeonh8CIhjBBxFq9Sx", "exams", "file", ["T20"], "gold answers -> grader eval"),
    ("X01", "CS224N midterm 2018 solution", "1qqoHoNbURHv4GjzIr1Jv6w0T2A8J8b4n", "extexams", "file", ["T20"], ""),
    ("X02", "UT CS388 fa23 midterm solutions", "1DjwOPtKdFKpvRHehOcFwTlg-QUVURDhn", "extexams", "file", ["T20"], ""),
    ("X03", "UT CS371N fa23 midterm solutions", "1J7pMiAAoQDnRaOTB6tFm0J-awYFh35EF", "extexams", "file", ["T20"], ""),
    ("X04", "Practice midterm", "1UxVcC6z9ckXIlHRFdDR71CijGjqkLi4H", "extexams", "file", ["T20"], ""),
    ("X05", "MIT 6.8610 100-question challenge", "1I4Fk6pR_6mX7Vurx8CkruaOav3qDEipD", "extexams", "file", ["T20"], "large question pool"),
    ("X06", "15_review", "12WnkJ4P0Q5G3yTQghkaY1fHLivs4a3aq", "extexams", "file", ["T20"], "review deck"),
    ("X07", "10-apps", "1wXdaeC8GVB6EH-H2EBVc3yJ816YHubJj", "extexams", "file", ["T20"], ""),
    # --- Tutorials ---
    ("U01", "NLP Tutorial Sheet 1", "1kHDBP6nNbANm9tdiEUgjSzDQu1RlV37I", "tuto", "file", ["T20", "T02", "T03"], "exercise style reference for generator"),
    ("U02", "HW1", "1Z97jU-zGsqwNkaITBjyDpjY49sgM4i26", "tuto", "file", ["T20", "T03"], "coding assignment -> code grader test case"),
    # --- Research papers ---
    ("R01", "Attention Is All You Need (1706.03762)", "1dGk_J7z_vXmi3MTxNHUtlUC5Raj7PhZH", "papers", "file", ["T08"], ""),
    ("R02", "BERT (1810.04805)", "1ub2LeMuiH3vdBkgZD1GNh334o8faHtfn", "papers", "file", ["T10"], ""),
    ("R03", "GPT-3: LMs are few-shot learners (2005.14165)", "1NVan73RfOlYy5DlQYQeyPm6L8uhcyGdP", "papers", "file", ["T09"], ""),
    ("R04", "LoRA (2106.09685)", "1gXn4KjTWBglL_y7HlSjzScQa-Nsaf0aw", "papers", "file", ["T13"], "fine-tuning method for experts"),
    ("R05", "LLMs for Education: survey & outlook (2403.18105)", "1AHAYCUmPD_Xf5PF1e2stWZE84bhOE_1n", "papers", "file", ["T16"], "related work for paper"),
    ("R06", "Mixture of Experts in LLMs, review (2507.11181)", "1FONMJKzRd2za6ofnRZjyPRXiPm3cOIlb", "papers", "file", ["T15"], "core reference for approach A2"),
    ("R07", "Unified acoustic-speech-language embedding space (Nature Hum. Behav.)", "14O0lDwVgDSbO9yS4oWhRgVtw5RrQcr-I", "papers", "file", ["T05"], "low relevance"),
    ("R08", "Studying memory narratives with NLP", "1MXOdVYXobYtMCIB2cofvvNhsmtzQKZzf", "papers", "file", ["T01"], "low relevance"),
    ("R09", "TechWord: technology lexical database via NLP", "1k7nnqAUP2QIVXgXQ-o3NhJmG5EzDYlbA", "papers", "file", ["T01"], "low relevance"),
    # --- Books ---
    ("B01", "Jurafsky & Martin, Speech and Language Processing (copy 1)", "1ASUOvMaKeE4q2NgPCCTnjuoq1pu0DC9n", "books", "file", ["T01", "T03", "T04", "T05", "T08", "T09", "T11", "T12"], "course textbook"),
    ("B02", "Jurafsky & Martin, Speech and Language Processing (copy 2)", "1VgEaLgdfiQlP0D9EQ3U-qpK1wINQh1Pq", "books", "file", ["T01", "T03", "T04", "T05", "T08", "T09", "T11", "T12"], "duplicate edition"),
    ("B03", "NLP with Transformers (Tunstall et al., Hugging Face)", "1yI5Mkr39smyJ1OUrsRESV6IoxgTZHYEa", "books", "file", ["T08", "T09", "T13", "T19"], "practical HF reference"),
    ("B04", "NLP with Python / NLTK (Bird, Klein, Loper)", "1Hus-OSIPDjYDihqrGmJpPQ1di07mh9eH", "books", "file", ["T01", "T02", "T04"], ""),
    ("B05", "Deep Learning for NLP (Brownlee)", "1frtcrwJrJWhhvrgG-ewPaw29eOi6PqJI", "books", "file", ["T05", "T06", "T07"], ""),
    ("B06", "Python NLP Exercises: Basics to BERT (Cage)", "15U2pQp2PujozbM730q9lXmsOmVYKZw2H", "code", "file", ["T20", "T01", "T10"], "coding-exercise source"),
    ("B07", "LNAI 3230 EsTAL 2004 proceedings", "1XQ2tPxCqBPzSbjAKhFrgRpneIHMgSBR3", "books", "file", ["T01"], "226 MB, low relevance"),
    ("B08", "LNCS 3999 NLDB 2006 proceedings", "1d3L4nArhQCb2iukFkNmZnrYkSihie0xf", "books", "file", ["T01"], "low relevance"),
    ("B09", "NLDB 10th conf. proceedings", "1U99pjkyQwcTYwogFC_7jXxx8mmhEfC4W", "books", "file", ["T01"], "low relevance"),
    ("B10", "NLDB 5th conf. proceedings", "18bpQHTMFJFKWUSIV7SA3MdwE165cgKD6", "books", "file", ["T01"], "low relevance"),
    ("B11", "NLDB 16th conf. proceedings", "1JqdY__XDNn6TZRiTZmb9bCmMutUKvJYS", "books", "file", ["T01"], "low relevance"),
    ("B12", "Progress in Machine Translation", "1XVnStxkhnvtR0O5z1OvAiNRBV0_fadTY", "books", "file", ["T01"], "low relevance"),
    ("B13", "NL Understanding & Logic Programming I", "13bbOtxGLwJLbvBC3FnjGnSxUFbrB9iDl", "books", "file", ["T12"], "low relevance"),
    ("B14", "NL Understanding & Logic Programming II", "1s8M2EEChbAAMBctx8rWWDD7BcjFHHNRu", "books", "file", ["T12"], "low relevance"),
    ("B15", "NL Understanding & Logic Programming III", "1z0T_9RHBPKyJ4KJaotFCy9zCtxKCFGW-", "books", "file", ["T12"], "low relevance"),
    # --- Code & notebooks (folders) ---
    ("K01", "Karpathy 001 micrograd", "1B-mkQCcKKLa2gunyDlVshVHM9bg5WPuY", "karpathy", "folder", ["T06"], "code-execution-prediction examples"),
    ("K02", "Karpathy 002 makemore bigrams", "17vzBTm44nLYomQXz31LefLhOQKXqb4Ud", "karpathy", "folder", ["T03"], ""),
    ("K03", "Karpathy 003 makemore MLP", "1fwWF9uDl1ygPPDIPNhqTNCFH04v19TN3", "karpathy", "folder", ["T06"], ""),
    ("K04", "Karpathy 004 makemore BatchNorm", "1CaIOYegm2OzM2IIrJGCCtHOQF0SvSI7i", "karpathy", "folder", ["T06"], ""),
    ("K05", "Karpathy 005 backprop ninja", "1bJX-6P8SqVWbXp_eePbV5vwjHT3Y4eSx", "karpathy", "folder", ["T06"], "derivation-step examples"),
    ("K06", "Karpathy 006 WaveNet", "1qfk9cknbFOB6nYV3knMGSfACUrGm2gGU", "karpathy", "folder", ["T07"], ""),
    ("K07", "Karpathy 007 GPT from scratch", "1cNrx0_RidBY06RPPLNFh6peTJH3O3Uj_", "karpathy", "folder", ["T08"], ""),
    ("K08", "Karpathy 008 minBPE", "1Gh81Az6sn96GYv7r8RqevmOKmRZz9JSZ", "karpathy", "folder", ["T02"], ""),
    ("K09", "Karpathy 009 GPT-2", "1IgsqfLN5Dy4sjNf0oq055BfmhXluAwu6", "karpathy", "folder", ["T09"], ""),
    ("H01", "HF LLM course notebooks (chapters 1-13)", "14Qzjvkl3gBdb_8WEI1xz81IKaH39itYR", "hf", "folder", ["T08", "T09", "T13", "T11"], "fine-tuning recipes"),
    ("H02", "HF smolagents docs notebooks", "14A922di_-slIK3EHHQNWO6UzgYlPFwCQ", "hf", "folder", ["T17"], "router/agent patterns for A2"),
    ("H03", "HF transformers docs notebooks", "1GlXHRuOvJs1CtI1UhJQmwfKChLD6wdVI", "hf", "folder", ["T08", "T13"], ""),
]


def build():
    nodes, edges = [], []
    nodes.append({"id": "P", "type": "project", **PROJECT})
    for k, v in COMPONENTS.items():
        nodes.append({"id": k, "type": "component", "title": v}); edges.append(("P", k, "has_component"))
    for k, v in APPROACHES.items():
        nodes.append({"id": k, "type": "approach", "title": v}); edges.append(("P", k, "evaluates_approach"))
    for k, v in TOPICS.items():
        nodes.append({"id": k, "type": "topic", "title": v})
        for c in TOPIC_TO_COMPONENT.get(k, []): edges.append((k, c, "supports"))
        for a in TOPIC_TO_APPROACH.get(k, []): edges.append((k, a, "supports"))
    for k, (t, i) in FOLDERS.items():
        nodes.append({"id": "F_" + k, "type": "folder", "title": t, "url": D(i)})
    for rid, title, did, folder, kind, topics, note in RESOURCES:
        nodes.append({"id": rid, "type": "resource", "kind": kind, "title": title,
                      "url": D(did) if kind == "folder" else F(did), "folder": folder, "note": note})
        edges.append(("F_" + folder, rid, "contains"))
        for t in topics: edges.append((rid, t, "covers"))
    return {"meta": {"drive_root": DRIVE_ROOT, "generated": "2026-11-29",
                     "how_to_query": "find topic id -> follow 'covers' edges backwards to resources"},
            "nodes": nodes, "edges": [{"src": s, "dst": d, "rel": r} for s, d, r in edges]}


def index_md(g):
    res = [n for n in g["nodes"] if n["type"] == "resource"]
    by_topic = defaultdict(list)
    for e in g["edges"]:
        if e["rel"] == "covers": by_topic[e["dst"]].append(e["src"])
    rmap = {n["id"]: n for n in res}
    L = ["# NLProf knowledge graph", "",
         f"Source: [Drive folder]({DRIVE_ROOT}). Machine-readable graph: `graph.json` (nodes + edges).",
         "Regenerate with `python tools/build_graph.py`.", "",
         "## Project facts", "",
         f"- **Deadline:** {PROJECT['deadline']}",
         "- **Grading:** paper 40%, code + notebook 10%, demo + Q&A 50%",
         "- **Deliverables:** " + "; ".join(PROJECT["deliverables"]),
         "- **Directives:** " + "; ".join(PROJECT["directives"]), "",
         "## Overview", "", "```mermaid", "graph LR",
         '  P["NLProf"]']
    for k, v in APPROACHES.items(): L.append(f'  P --> {k}["{v.split(" (")[0]}"]')
    for k, v in COMPONENTS.items(): L.append(f'  P --> {k}["{v.split(" (")[0]}"]')
    for t, comps in TOPIC_TO_COMPONENT.items():
        for c in comps: L.append(f'  {t}["{TOPICS[t]}"] -.-> {c}')
    for t, aps in TOPIC_TO_APPROACH.items():
        for a in aps: L.append(f'  {t} -.-> {a}')
    L += ["```", "", "## Fast lookup: topic -> resources", ""]
    for t, name in TOPICS.items():
        L.append(f"### {t} {name}")
        for rid in by_topic.get(t, []):
            r = rmap[rid]; note = f" — {r['note']}" if r["note"] else ""
            L.append(f"- [{r['title']}]({r['url']}) `{rid}`{note}")
        L.append("")
    L += ["## Folders", ""]
    for k, (t, i) in FOLDERS.items(): L.append(f"- [{t}]({D(i)})")
    L += ["", f"_{len(res)} resources, {len(TOPICS)} topics, {len(g['edges'])} edges._", ""]
    return "\n".join(L)


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "..", "docs", "knowledge-graph")
    os.makedirs(out, exist_ok=True)
    g = build()
    json.dump(g, open(os.path.join(out, "graph.json"), "w"), indent=1, ensure_ascii=False)
    open(os.path.join(out, "INDEX.md"), "w").write(index_md(g))
    print("wrote", out, len(g["nodes"]), "nodes", len(g["edges"]), "edges")
