# Running on a Colab or Kaggle T4

Choose a T4 GPU runtime, then run these cells in order. The first two steps (N7 and the check in N12) come before any full training run.

```bash
!git clone -b claude/project-thread-rarcy6 https://github.com/NourTLIBA/NLProf.git
%cd NLProf
!pip install -q -r services/moe/train/requirements.txt
```

**1. Benchmark (N7).** Commit the JSON file and copy its numbers into `services/moe/MODEL_CHOICE.md`.

```bash
!python services/moe/bench/bench_model.py --out results/model_bench_qwen3_4b.json
```

**2. Build the training sets.** Until PR 2 is merged, take the data from its branch:

```bash
!git fetch -q origin abderraouf && git checkout -q FETCH_HEAD -- data eval
!python -m services.moe.data_prep.build_expert_sets
```

**3. Ten-step check (N12).** Continue only if it ends with a dev loss.

```bash
!python -m services.moe.train.train_expert --expert explainer --max-steps 10
```

**4. Train (N13 to N16).** One expert at a time. Log in to Hugging Face first if you use `--push`.

```bash
!python -m services.moe.train.train_expert --expert explainer --push <user>/nlprof-explainer
```

Commit `results/loss_<expert>.json`. The `adapters/` folder is not for Git: download it or push it to the Hub before the session ends, because Colab deletes it.
