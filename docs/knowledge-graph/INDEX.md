# NLProf knowledge graph

Source: [Drive folder](https://drive.google.com/drive/folders/1q2rIwdL0wHrRGLMCzxO_wrvy-XjgxgLG). Machine-readable graph: `graph.json` (nodes + edges).
Regenerate with `python tools/build_graph.py`.

## Project facts

- **Deadline:** 2027-01-02T23:59:00 (Google Classroom, no late submissions)
- **Grading:** paper 40%, code + notebook 10%, demo + Q&A 50%
- **Deliverables:** Scientific paper (course template); Explained Jupyter/Python notebooks + code; Compressed archive (report + code); Live demo + individual Q&A
- **Directives:** Team leader elected; Periodic meetings with minutes (present/absent, agenda, decisions, tasks); Individual marks depend on contribution and Q&A

## Overview

```mermaid
graph LR
  P["NLProf"]
  P --> A1["Classical RAG pipeline"]
  P --> A2["MoE with task-level routers"]
  P --> C1["Data collection & curation"]
  P --> C2["LLM adaptation & fine-tuning"]
  P --> C3["Interactive app"]
  P --> C4["Safety & trust"]
  P --> C5["System evaluation"]
  T11["QA, IR & RAG"] -.-> C1
  T11["QA, IR & RAG"] -.-> C2
  T11["QA, IR & RAG"] -.-> C3
  T13["Fine-tuning, PEFT (LoRA), instruction tuning, RLHF"] -.-> C2
  T15["Mixture of Experts"] -.-> C2
  T16["LLMs in education"] -.-> C3
  T16["LLMs in education"] -.-> C5
  T14["Evaluation of NLP systems"] -.-> C5
  T20["Exam / quiz bank (Q&A pairs)"] -.-> C1
  T20["Exam / quiz bank (Q&A pairs)"] -.-> C3
  T20["Exam / quiz bank (Q&A pairs)"] -.-> C4
  T20["Exam / quiz bank (Q&A pairs)"] -.-> C5
  T19["Deployment (API, front-end)"] -.-> C3
  T17["Agents & tool use"] -.-> C3
  T05["Vector semantics & embeddings"] -.-> C1
  T11 -.-> A1
  T05 -.-> A1
  T15 -.-> A2
  T13 -.-> A2
  T17 -.-> A2
```

## Fast lookup: topic -> resources

### T01 Intro to NLP & text processing
- [Ch01 Introduction TALN](https://drive.google.com/file/d/1Pp7JyguOVqCi4YTbXIugE0nO3Z2gIKZX/view) `L01` — course lecture
- [Modern NLP D1 AM: intro, tools, Python strings](https://drive.google.com/file/d/1CCDC36VUPbnXEPzkmzvzYUNPJfSvuG9V/view) `W11` — workshop deck
- [Modern NLP D1 PM: ML 101, text processing](https://drive.google.com/file/d/1kqeX3u-eNdwjuDj248XDFEpo8LwhQ4LO/view) `W12` — workshop deck
- [011-02 Python basics (solution)](https://drive.google.com/file/d/1FZnQbvoGG-EmIOKwBkOR7KBCZ2TvFZQj/view) `W11s` — exercise solution
- [012-03 NLP text processing (solution)](https://drive.google.com/file/d/192N_1tj-pvJ1gfsKO2290Mcv61D1S1x0/view) `W12s` — exercise solution
- [Studying memory narratives with NLP](https://drive.google.com/file/d/1MXOdVYXobYtMCIB2cofvvNhsmtzQKZzf/view) `R08` — low relevance
- [TechWord: technology lexical database via NLP](https://drive.google.com/file/d/1k7nnqAUP2QIVXgXQ-o3NhJmG5EzDYlbA/view) `R09` — low relevance
- [Jurafsky & Martin, Speech and Language Processing (copy 1)](https://drive.google.com/file/d/1ASUOvMaKeE4q2NgPCCTnjuoq1pu0DC9n/view) `B01` — course textbook
- [Jurafsky & Martin, Speech and Language Processing (copy 2)](https://drive.google.com/file/d/1VgEaLgdfiQlP0D9EQ3U-qpK1wINQh1Pq/view) `B02` — duplicate edition
- [NLP with Python / NLTK (Bird, Klein, Loper)](https://drive.google.com/file/d/1Hus-OSIPDjYDihqrGmJpPQ1di07mh9eH/view) `B04`
- [Python NLP Exercises: Basics to BERT (Cage)](https://drive.google.com/file/d/15U2pQp2PujozbM730q9lXmsOmVYKZw2H/view) `B06` — coding-exercise source
- [LNAI 3230 EsTAL 2004 proceedings](https://drive.google.com/file/d/1XQ2tPxCqBPzSbjAKhFrgRpneIHMgSBR3/view) `B07` — 226 MB, low relevance
- [LNCS 3999 NLDB 2006 proceedings](https://drive.google.com/file/d/1d3L4nArhQCb2iukFkNmZnrYkSihie0xf/view) `B08` — low relevance
- [NLDB 10th conf. proceedings](https://drive.google.com/file/d/1U99pjkyQwcTYwogFC_7jXxx8mmhEfC4W/view) `B09` — low relevance
- [NLDB 5th conf. proceedings](https://drive.google.com/file/d/18bpQHTMFJFKWUSIV7SA3MdwE165cgKD6/view) `B10` — low relevance
- [NLDB 16th conf. proceedings](https://drive.google.com/file/d/1JqdY__XDNn6TZRiTZmb9bCmMutUKvJYS/view) `B11` — low relevance
- [Progress in Machine Translation](https://drive.google.com/file/d/1XVnStxkhnvtR0O5z1OvAiNRBV0_fadTY/view) `B12` — low relevance

### T02 Regex, tokenization, edit distance, BPE
- [Ch02 Regex, Tokenization, Edit Distance (parts 1-2)](https://drive.google.com/file/d/1YMfXZNZVuLVi-OOL8k6cwbNW5EjfI4wJ/view) `L02` — course lecture
- [012-03 NLP text processing (solution)](https://drive.google.com/file/d/192N_1tj-pvJ1gfsKO2290Mcv61D1S1x0/view) `W12s` — exercise solution
- [NLP Tutorial Sheet 1](https://drive.google.com/file/d/1kHDBP6nNbANm9tdiEUgjSzDQu1RlV37I/view) `U01` — exercise style reference for generator
- [NLP with Python / NLTK (Bird, Klein, Loper)](https://drive.google.com/file/d/1Hus-OSIPDjYDihqrGmJpPQ1di07mh9eH/view) `B04`
- [Karpathy 008 minBPE](https://drive.google.com/drive/folders/1Gh81Az6sn96GYv7r8RqevmOKmRZz9JSZ) `K08`

### T03 N-gram language models
- [Ch03 Language Modeling](https://drive.google.com/file/d/1QRMJMdW0jZ97MvEOL7GwriCBpETtIWdd/view) `L03` — course lecture
- [slp04 (Naive Bayes & sentiment, with HW1 grading notes)](https://drive.google.com/file/d/1p7sGaYhnhpa5I2c08b5PpCZj5e2IVJ8E/view) `L04b` — contains a real marking-penalty example (useful for grader rubric)
- [CS224N L05 RNN LM](https://drive.google.com/file/d/1nUeDk6XxvIhWiWluIKMTe8LYJoR0eaMK/view) `S05`
- [NLP Tutorial Sheet 1](https://drive.google.com/file/d/1kHDBP6nNbANm9tdiEUgjSzDQu1RlV37I/view) `U01` — exercise style reference for generator
- [HW1](https://drive.google.com/file/d/1Z97jU-zGsqwNkaITBjyDpjY49sgM4i26/view) `U02` — coding assignment -> code grader test case
- [Jurafsky & Martin, Speech and Language Processing (copy 1)](https://drive.google.com/file/d/1ASUOvMaKeE4q2NgPCCTnjuoq1pu0DC9n/view) `B01` — course textbook
- [Jurafsky & Martin, Speech and Language Processing (copy 2)](https://drive.google.com/file/d/1VgEaLgdfiQlP0D9EQ3U-qpK1wINQh1Pq/view) `B02` — duplicate edition
- [Karpathy 002 makemore bigrams](https://drive.google.com/drive/folders/17vzBTm44nLYomQXz31LefLhOQKXqb4Ud) `K02`

### T04 Text classification (Naive Bayes, logistic regression)
- [Ch04 Naive Bayes, Text Classification, Sentiment](https://drive.google.com/file/d/1jz6ug7deAv7zGIAgIEi3bjHMlbmzTZ5-/view) `L04` — course lecture
- [slp04 (Naive Bayes & sentiment, with HW1 grading notes)](https://drive.google.com/file/d/1p7sGaYhnhpa5I2c08b5PpCZj5e2IVJ8E/view) `L04b` — contains a real marking-penalty example (useful for grader rubric)
- [Ch05 Logistic Regression](https://drive.google.com/file/d/1_As4PyGwBsEDNAo4saK5pKxYwFjRgZP6/view) `L05` — course lecture
- [Jurafsky & Martin, Speech and Language Processing (copy 1)](https://drive.google.com/file/d/1ASUOvMaKeE4q2NgPCCTnjuoq1pu0DC9n/view) `B01` — course textbook
- [Jurafsky & Martin, Speech and Language Processing (copy 2)](https://drive.google.com/file/d/1VgEaLgdfiQlP0D9EQ3U-qpK1wINQh1Pq/view) `B02` — duplicate edition
- [NLP with Python / NLTK (Bird, Klein, Loper)](https://drive.google.com/file/d/1Hus-OSIPDjYDihqrGmJpPQ1di07mh9eH/view) `B04`

### T05 Vector semantics & embeddings
- [Ch06 Vector Semantics & Embeddings](https://drive.google.com/file/d/1e6JiDIM6qh8cpdW4RlgbDMMV3OJXAgyo/view) `L06` — course lecture
- [Modern NLP D1 PM: ML 101, text processing](https://drive.google.com/file/d/1kqeX3u-eNdwjuDj248XDFEpo8LwhQ4LO/view) `W12` — workshop deck
- [Modern NLP D2 AM: deep learning, embeddings](https://drive.google.com/file/d/1vgvNaPbma6e4NZP8TD5ATfHJtshCVspG/view) `W21` — workshop deck
- [021-02 NLP embedding (solution)](https://drive.google.com/file/d/1evUqbNh96wRxXRDLVoGn3Zt2SLOWWKx_/view) `W21s` — exercise solution
- [CS224N L01 Word vectors 1](https://drive.google.com/file/d/1filvi3xjXb4tD8nFj-3ft5ERpM8I_4F5/view) `S01`
- [CS224N L02 Word vectors 2](https://drive.google.com/file/d/19pz63rwUST3St9X-4wtaS8z4O_yMNoDG/view) `S02`
- [Unified acoustic-speech-language embedding space (Nature Hum. Behav.)](https://drive.google.com/file/d/14O0lDwVgDSbO9yS4oWhRgVtw5RrQcr-I/view) `R07` — low relevance
- [Jurafsky & Martin, Speech and Language Processing (copy 1)](https://drive.google.com/file/d/1ASUOvMaKeE4q2NgPCCTnjuoq1pu0DC9n/view) `B01` — course textbook
- [Jurafsky & Martin, Speech and Language Processing (copy 2)](https://drive.google.com/file/d/1VgEaLgdfiQlP0D9EQ3U-qpK1wINQh1Pq/view) `B02` — duplicate edition
- [Deep Learning for NLP (Brownlee)](https://drive.google.com/file/d/1frtcrwJrJWhhvrgG-ewPaw29eOi6PqJI/view) `B05`

### T06 Neural networks & backprop
- [Ch07 Neural Networks](https://drive.google.com/file/d/1M6jvYG9UMPyOpXgBbVer5ysA2SXYN9Wv/view) `L07` — course lecture
- [Modern NLP D2 AM: deep learning, embeddings](https://drive.google.com/file/d/1vgvNaPbma6e4NZP8TD5ATfHJtshCVspG/view) `W21` — workshop deck
- [CS224N L03 Neural nets](https://drive.google.com/file/d/1KpZxHtMtMGnU5hOyKfBr3C0ag5sgnn0S/view) `S03`
- [Deep Learning for NLP (Brownlee)](https://drive.google.com/file/d/1frtcrwJrJWhhvrgG-ewPaw29eOi6PqJI/view) `B05`
- [Karpathy 001 micrograd](https://drive.google.com/drive/folders/1B-mkQCcKKLa2gunyDlVshVHM9bg5WPuY) `K01` — code-execution-prediction examples
- [Karpathy 003 makemore MLP](https://drive.google.com/drive/folders/1fwWF9uDl1ygPPDIPNhqTNCFH04v19TN3) `K03`
- [Karpathy 004 makemore BatchNorm](https://drive.google.com/drive/folders/1CaIOYegm2OzM2IIrJGCCtHOQF0SvSI7i) `K04`
- [Karpathy 005 backprop ninja](https://drive.google.com/drive/folders/1bJX-6P8SqVWbXp_eePbV5vwjHT3Y4eSx) `K05` — derivation-step examples

### T07 RNNs / LSTMs
- [Ch08 RNNs & LSTMs](https://drive.google.com/file/d/1TBknbit0J74_DPMrXxPXVA670odRSjUA/view) `L08` — course lecture
- [CS224N L05 RNN LM](https://drive.google.com/file/d/1nUeDk6XxvIhWiWluIKMTe8LYJoR0eaMK/view) `S05`
- [CS224N L06 Fancy RNNs](https://drive.google.com/file/d/1Zr4FDzVFHKhNp8OuZ6g8Hfsjh9PIx-mZ/view) `S06`
- [Deep Learning for NLP (Brownlee)](https://drive.google.com/file/d/1frtcrwJrJWhhvrgG-ewPaw29eOi6PqJI/view) `B05`
- [Karpathy 006 WaveNet](https://drive.google.com/drive/folders/1qfk9cknbFOB6nYV3knMGSfACUrGm2gGU) `K06`

### T08 Transformers & attention
- [Ch09 The Transformer](https://drive.google.com/file/d/1ishCvV1f0r0hNsArxfteZ2YQYxpbujhf/view) `L09` — course lecture
- [CS224N L08 Transformers](https://drive.google.com/file/d/1XMyhirX9m7oqBqWnc8guWt-AadcLImPh/view) `S08`
- [Attention Is All You Need (1706.03762)](https://drive.google.com/file/d/1dGk_J7z_vXmi3MTxNHUtlUC5Raj7PhZH/view) `R01`
- [Jurafsky & Martin, Speech and Language Processing (copy 1)](https://drive.google.com/file/d/1ASUOvMaKeE4q2NgPCCTnjuoq1pu0DC9n/view) `B01` — course textbook
- [Jurafsky & Martin, Speech and Language Processing (copy 2)](https://drive.google.com/file/d/1VgEaLgdfiQlP0D9EQ3U-qpK1wINQh1Pq/view) `B02` — duplicate edition
- [NLP with Transformers (Tunstall et al., Hugging Face)](https://drive.google.com/file/d/1yI5Mkr39smyJ1OUrsRESV6IoxgTZHYEa/view) `B03` — practical HF reference
- [Karpathy 007 GPT from scratch](https://drive.google.com/drive/folders/1cNrx0_RidBY06RPPLNFh6peTJH3O3Uj_) `K07`
- [HF LLM course notebooks (chapters 1-13)](https://drive.google.com/drive/folders/14Qzjvkl3gBdb_8WEI1xz81IKaH39itYR) `H01` — fine-tuning recipes
- [HF transformers docs notebooks](https://drive.google.com/drive/folders/1GlXHRuOvJs1CtI1UhJQmwfKChLD6wdVI) `H03`

### T09 LLMs & pretraining
- [Ch10 Large Language Models](https://drive.google.com/file/d/1hRv2NET1JuS-NVFEgBiQIQmt9D-lxZNu/view) `L10` — course lecture
- [Modern NLP D3 PM: pretrained transformers, fine-tuning](https://drive.google.com/file/d/1Wp4pC8rQ3iu8Bp7krKoptff7sAJiyIeA/view) `W32` — workshop deck
- [032-02 Pretrained models (solution)](https://drive.google.com/file/d/140SG_o7ktDmnt0V1GsReuno6hhVJYo60/view) `W32s` — exercise solution
- [Modern NLP D4 PM: LLMs, ChatGPT, ecosystem, agents](https://drive.google.com/file/d/1IGjncUXoQE4fxBgRpep1pQ5iFkH5VPSP/view) `W42` — workshop deck
- [CS224N L09 Pretraining](https://drive.google.com/file/d/1PzhP197BAVM3yO2Ym_Npth0grxKDKMVe/view) `S09`
- [GPT-3: LMs are few-shot learners (2005.14165)](https://drive.google.com/file/d/1NVan73RfOlYy5DlQYQeyPm6L8uhcyGdP/view) `R03`
- [Jurafsky & Martin, Speech and Language Processing (copy 1)](https://drive.google.com/file/d/1ASUOvMaKeE4q2NgPCCTnjuoq1pu0DC9n/view) `B01` — course textbook
- [Jurafsky & Martin, Speech and Language Processing (copy 2)](https://drive.google.com/file/d/1VgEaLgdfiQlP0D9EQ3U-qpK1wINQh1Pq/view) `B02` — duplicate edition
- [NLP with Transformers (Tunstall et al., Hugging Face)](https://drive.google.com/file/d/1yI5Mkr39smyJ1OUrsRESV6IoxgTZHYEa/view) `B03` — practical HF reference
- [Karpathy 009 GPT-2](https://drive.google.com/drive/folders/1IgsqfLN5Dy4sjNf0oq055BfmhXluAwu6) `K09`
- [HF LLM course notebooks (chapters 1-13)](https://drive.google.com/drive/folders/14Qzjvkl3gBdb_8WEI1xz81IKaH39itYR) `H01` — fine-tuning recipes

### T10 Masked LMs (BERT)
- [Ch11 Masked Language Models](https://drive.google.com/file/d/1ZFCBvUAd3syUNjXZa4ViM0NsZFrOH_iU/view) `L11` — course lecture
- [CS224N L09 Pretraining](https://drive.google.com/file/d/1PzhP197BAVM3yO2Ym_Npth0grxKDKMVe/view) `S09`
- [BERT (1810.04805)](https://drive.google.com/file/d/1ub2LeMuiH3vdBkgZD1GNh334o8faHtfn/view) `R02`
- [Python NLP Exercises: Basics to BERT (Cage)](https://drive.google.com/file/d/15U2pQp2PujozbM730q9lXmsOmVYKZw2H/view) `B06` — coding-exercise source

### T11 QA, IR & RAG
- [Ch14 Question Answering, IR and RAG](https://drive.google.com/file/d/1eQO0urV3g5bb5bY0mggz-2fW78W0t3uo/view) `L14` — core reference for approach A1
- [CS224N L13 QA](https://drive.google.com/file/d/1ke2HPqKTa-wSxLcleCAvyp7QcDox0_9a/view) `S13`
- [Jurafsky & Martin, Speech and Language Processing (copy 1)](https://drive.google.com/file/d/1ASUOvMaKeE4q2NgPCCTnjuoq1pu0DC9n/view) `B01` — course textbook
- [Jurafsky & Martin, Speech and Language Processing (copy 2)](https://drive.google.com/file/d/1VgEaLgdfiQlP0D9EQ3U-qpK1wINQh1Pq/view) `B02` — duplicate edition
- [HF LLM course notebooks (chapters 1-13)](https://drive.google.com/drive/folders/14Qzjvkl3gBdb_8WEI1xz81IKaH39itYR) `H01` — fine-tuning recipes

### T12 Parsing (constituency, dependency)
- [Ch18 CFGs & Constituency Parsing](https://drive.google.com/file/d/1yY494lBFxHZrTCUG6_8AG4i4xkROnidf/view) `L18` — course lecture
- [Ch19 Dependency Parsing](https://drive.google.com/file/d/1b9plytzAzoea2nzO7UmkYacRZl-BI39e/view) `L19` — course lecture
- [CS224N L04 Dependency parsing](https://drive.google.com/file/d/1chizp-NZNyDTy_-mQbJnmGr9yQtrYL5F/view) `S04`
- [Jurafsky & Martin, Speech and Language Processing (copy 1)](https://drive.google.com/file/d/1ASUOvMaKeE4q2NgPCCTnjuoq1pu0DC9n/view) `B01` — course textbook
- [Jurafsky & Martin, Speech and Language Processing (copy 2)](https://drive.google.com/file/d/1VgEaLgdfiQlP0D9EQ3U-qpK1wINQh1Pq/view) `B02` — duplicate edition
- [NL Understanding & Logic Programming I](https://drive.google.com/file/d/13bbOtxGLwJLbvBC3FnjGnSxUFbrB9iDl/view) `B13` — low relevance
- [NL Understanding & Logic Programming II](https://drive.google.com/file/d/1s8M2EEChbAAMBctx8rWWDD7BcjFHHNRu/view) `B14` — low relevance
- [NL Understanding & Logic Programming III](https://drive.google.com/file/d/1z0T_9RHBPKyJ4KJaotFCy9zCtxKCFGW-/view) `B15` — low relevance

### T13 Fine-tuning, PEFT (LoRA), instruction tuning, RLHF
- [Modern NLP D3 PM: pretrained transformers, fine-tuning](https://drive.google.com/file/d/1Wp4pC8rQ3iu8Bp7krKoptff7sAJiyIeA/view) `W32` — workshop deck
- [CS224N L10 Instruction tuning & RLHF](https://drive.google.com/file/d/1FLvZtHbeFHfkJKo1XdWc8QJdNXwrx4yh/view) `S10`
- [CS224N L11 Adaptation](https://drive.google.com/file/d/1J7q6VbQJ6MeSyq4c4SsFbXd4Z8hEnPtf/view) `S11` — PEFT / LoRA background for C2
- [LoRA (2106.09685)](https://drive.google.com/file/d/1gXn4KjTWBglL_y7HlSjzScQa-Nsaf0aw/view) `R04` — fine-tuning method for experts
- [NLP with Transformers (Tunstall et al., Hugging Face)](https://drive.google.com/file/d/1yI5Mkr39smyJ1OUrsRESV6IoxgTZHYEa/view) `B03` — practical HF reference
- [HF LLM course notebooks (chapters 1-13)](https://drive.google.com/drive/folders/14Qzjvkl3gBdb_8WEI1xz81IKaH39itYR) `H01` — fine-tuning recipes
- [HF transformers docs notebooks](https://drive.google.com/drive/folders/1GlXHRuOvJs1CtI1UhJQmwfKChLD6wdVI) `H03`

### T14 Evaluation of NLP systems
- [Modern NLP D5 AM: evaluation test & project conditions](https://drive.google.com/file/d/1EGpoXE9TE4iBqdTlnUtn9T4zLKGH3zSA/view) `W51` — workshop deck
- [CS224N L07 Final project](https://drive.google.com/file/d/1hHbmMQGzupnZZEaFKYIiibjE37l1g-CR/view) `S07` — project methodology tips
- [CS224N L12 Evaluation](https://drive.google.com/file/d/1iEgJx7L9NeAtr2tLzAFnulsvIQnnvwJl/view) `S12` — metrics for C5

### T15 Mixture of Experts
- [Mixture of Experts in LLMs, review (2507.11181)](https://drive.google.com/file/d/1FONMJKzRd2za6ofnRZjyPRXiPm3cOIlb/view) `R06` — core reference for approach A2

### T16 LLMs in education
- [LLMs for Education: survey & outlook (2403.18105)](https://drive.google.com/file/d/1AHAYCUmPD_Xf5PF1e2stWZE84bhOE_1n/view) `R05` — related work for paper

### T17 Agents & tool use
- [Modern NLP D4 PM: LLMs, ChatGPT, ecosystem, agents](https://drive.google.com/file/d/1IGjncUXoQE4fxBgRpep1pQ5iFkH5VPSP/view) `W42` — workshop deck
- [HF smolagents docs notebooks](https://drive.google.com/drive/folders/14A922di_-slIK3EHHQNWO6UzgYlPFwCQ) `H02` — router/agent patterns for A2

### T18 Interpretability
- [CS224N guest lecture: interpretability](https://drive.google.com/file/d/10cSn6TuaS2QpJHxx8uTMwxf_fkoHGtwM/view) `S14`

### T19 Deployment (API, front-end)
- [Modern NLP D2 PM: FastAPI back-end, Streamlit front-end](https://drive.google.com/file/d/1mamRU9audEhuj7PBSm9mtJydxWcVj-QG/view) `W22` — useful template for app services
- [NLP with Transformers (Tunstall et al., Hugging Face)](https://drive.google.com/file/d/1yI5Mkr39smyJ1OUrsRESV6IoxgTZHYEa/view) `B03` — practical HF reference

### T20 Exam / quiz bank (Q&A pairs)
- [NLP all previous exams](https://drive.google.com/file/d/1hhkIRV1VcCUTINwfGC5IIQR7mcNvAHjZ/view) `E01` — seed for problem-solution dataset
- [NLP quiz](https://drive.google.com/file/d/16RYP1JscPL3_8-REVT1RPK0yk0AkXbcc/view) `E02`
- [NLP midterm exam with answers](https://drive.google.com/file/d/1se2DlDp_QUzJP-vmoNTFGVFodihaAygj/view) `E03` — gold answers -> grader eval
- [Quiz questions with answers](https://drive.google.com/file/d/1hTYGSrQGUmLD-Agr5a1_HBlqWQ8lRAEF/view) `E04` — gold answers -> grader eval
- [NLP final exam with answers (22 Jan 2024)](https://drive.google.com/file/d/1ndzV_HqTXxuMfxCeonh8CIhjBBxFq9Sx/view) `E05` — gold answers -> grader eval
- [CS224N midterm 2018 solution](https://drive.google.com/file/d/1qqoHoNbURHv4GjzIr1Jv6w0T2A8J8b4n/view) `X01`
- [UT CS388 fa23 midterm solutions](https://drive.google.com/file/d/1DjwOPtKdFKpvRHehOcFwTlg-QUVURDhn/view) `X02`
- [UT CS371N fa23 midterm solutions](https://drive.google.com/file/d/1J7pMiAAoQDnRaOTB6tFm0J-awYFh35EF/view) `X03`
- [Practice midterm](https://drive.google.com/file/d/1UxVcC6z9ckXIlHRFdDR71CijGjqkLi4H/view) `X04`
- [MIT 6.8610 100-question challenge](https://drive.google.com/file/d/1I4Fk6pR_6mX7Vurx8CkruaOav3qDEipD/view) `X05` — large question pool
- [15_review](https://drive.google.com/file/d/12WnkJ4P0Q5G3yTQghkaY1fHLivs4a3aq/view) `X06` — review deck
- [10-apps](https://drive.google.com/file/d/1wXdaeC8GVB6EH-H2EBVc3yJ816YHubJj/view) `X07`
- [NLP Tutorial Sheet 1](https://drive.google.com/file/d/1kHDBP6nNbANm9tdiEUgjSzDQu1RlV37I/view) `U01` — exercise style reference for generator
- [HW1](https://drive.google.com/file/d/1Z97jU-zGsqwNkaITBjyDpjY49sgM4i26/view) `U02` — coding assignment -> code grader test case
- [Python NLP Exercises: Basics to BERT (Cage)](https://drive.google.com/file/d/15U2pQp2PujozbM730q9lXmsOmVYKZw2H/view) `B06` — coding-exercise source

## Folders

- [Books](https://drive.google.com/drive/folders/1Xg_qwfXbo241rZdX_R1ECjPr15w1m8Gq)
- [Lectures_slides (course chapters + Modern NLP workshop decks)](https://drive.google.com/drive/folders/1Os6kRjkwxW2FWpRIM0XRQ0_z0yaDwwdk)
- [cs224n_slides/cs224n_slides (Stanford CS224N 2025)](https://drive.google.com/drive/folders/1tj8n_mgUXbDsMgrsTLpn3gSNgtQEwxoW)
- [cs224n_slides/exams (external exams w/ solutions)](https://drive.google.com/drive/folders/1_Oala-kssXGstcZcuIJQZZ1xptAEstds)
- [Exams (course exams & quizzes)](https://drive.google.com/drive/folders/1wXRvs4jGRxql98TxvjGI4GIfy68u5Gr1)
- [Research_papers](https://drive.google.com/drive/folders/1javdfjh289zmcJQgcP8ViwARbDEsYi3p)
- [Tutorial_exercises](https://drive.google.com/drive/folders/13JfC5p6UOHHLynK6AcdYyNYOD4nTtha2)
- [Code_&_notebooks](https://drive.google.com/drive/folders/1TNxfLf_UIWPs6e1qIQrt7-3SsdhhtP70)
- [Code_&_notebooks/Karpathy-Neural-Networks-Zero-to-Hero](https://drive.google.com/drive/folders/1rFqa7WczMRgm_22_2TG-3Prd_jm1HXRM)
- [Code_&_notebooks/huggin_face_notebooks](https://drive.google.com/drive/folders/1qZlvpuZmv_xxJZg2ay2kmzJNHQ5vXsTI)

_90 resources, 20 topics, 245 edges._
