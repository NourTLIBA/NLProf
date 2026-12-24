# Base model choice (task 2.1)

Status: **decision made, T4 measurements pending.** The numbers in the "Measured" table are filled in by running `bench/bench_model.py` once on a free Colab or Kaggle T4 (about 15 minutes). Until then the table holds estimates, marked as such.

## Constraints

- Training and serving must fit a **free Colab / Kaggle T4** (16 GB VRAM, fp16 only: no bf16, no FlashAttention 2).
- One base model is shared by **both** approaches (RAG and MoE), so the comparison measures the approach, not the model.
- Approach B needs **four LoRA adapters** on one base, swapped per request (PEFT `set_adapter`), so QLoRA support must be mature.
- Open licence that allows publishing the adapters (Expected Outcome: "open-source NLP educational model").
- Good at maths notation, Python, and both English and French (some course material is in French).

## Candidates

| Model | Params | Licence | Fine-tuning on a T4 | Notes |
|---|---|---|---|---|
| **Qwen3-4B-Instruct-2507** | 4B | Apache 2.0 | QLoRA 4-bit, standard transformer, well supported by PEFT, TRL and Unsloth | Non-thinking instruct model, strong maths and code for its size, long context. **Chosen.** |
| Qwen3.5-4B | 4B | Apache 2.0 | Unsloth advises **against QLoRA** for the Qwen3.5 family; LoRA must run in 16-bit, which is tight on a 16 GB T4 | Newer and stronger, thinking mode on by default (must be turned off). Upgrade path if we get a bigger GPU. |
| Gemma 4 E4B | ~4B effective | Gemma licence (check before publishing) | Unsloth has free Colab notebooks; loads in 16-bit, ~9–10 GB for LoRA | Multimodal, which we do not need. |
| Qwen2.5-3B-Instruct | 3B | Qwen research licence (3B is not Apache) | QLoRA, very well tested | Original plan choice; older. **Fallback** if Qwen3-4B does not fit. |
| Phi-4-mini-instruct | 3.8B | MIT | QLoRA | Mostly English; weaker on French course material. |

## Decision

**Base model: `Qwen/Qwen3-4B-Instruct-2507`, loaded in 4-bit NF4 (bitsandbytes) with fp16 compute.**

- Experts: one LoRA adapter per task (explainer, summariser, exercise generator, grading feedback), rank 16, alpha 32, dropout 0.05, on all attention and MLP projections, max sequence length 1024 (2048 for the summariser if memory allows).
- Router: does not use the LLM (embeddings + logistic regression, task 2.3), so it adds almost no latency.
- RAG (Massa, task 3.6) uses the same base model without adapters, so the comparison is fair.
- Fallback rule: if the T4 benchmark shows peak training memory above 14 GB at sequence length 1024 with batch 1 and gradient checkpointing, switch to `Qwen/Qwen2.5-3B-Instruct` and record it here.

## Expected and measured figures

| Metric | Estimate (before measuring) | Measured on T4 |
|---|---|---|
| Weights in 4-bit | about 2.5–3 GB | _run bench_ |
| Peak VRAM, generation (512 new tokens) | about 4–5 GB | _run bench_ |
| Generation speed, single request | about 15–25 tokens/s | _run bench_ |
| Peak VRAM, QLoRA step, seq 1024, batch 1, grad. checkpointing | about 7–9 GB | _run bench_ |
| Adapter swap time | under 50 ms | _run bench_ |

Estimates come from public QLoRA memory tables for 3–4B models (for example Unsloth's requirements table: about 3.5 GB for a 3B model in QLoRA before activations) plus activation memory at sequence length 1024. They are not measurements.

## How to measure

```bash
# In a Colab/Kaggle notebook with a T4 GPU
!pip install -q "transformers>=4.51" "peft>=0.13" "bitsandbytes>=0.44" accelerate
!python services/moe/bench/bench_model.py --model Qwen/Qwen3-4B-Instruct-2507 --out results/model_bench_qwen3_4b.json
```

Then copy the four numbers into the "Measured" column above and tick task 2.1 in the README.

## Sources

- KDnuggets, "Best small language models on Hugging Face right now" (May 2026): candidate list, licences, context lengths.
- agentpedia.codes, "How to fine-tune a small model for on-device use in 2026" (Nov 2026): Unsloth advice against QLoRA for Qwen3.5, Gemma 4 memory figures, T4 limits.
