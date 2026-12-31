"""Benchmark a base model on the GPU we will actually use (task 2.1).

Measures: 4-bit load memory, generation speed and peak memory, one QLoRA
training step's peak memory, and LoRA adapter swap time. Writes a JSON file.

    python services/moe/bench/bench_model.py --model Qwen/Qwen3-4B-Instruct-2507 --out results/model_bench.json

Needs a CUDA GPU and: transformers, peft, bitsandbytes, accelerate.
"""

import argparse
import json
import time
from pathlib import Path

PROMPTS = [
    "Explain why attention scores are divided by sqrt(d_k). Use LaTeX.",
    "Write a Python function that computes BLEU-1 for two token lists.",
    "Summarise in five bullet points how a transformer decoder generates text.",
]


def gib(x):
    return round(x / 2**30, 2)


def main():
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--new-tokens", type=int, default=256)
    ap.add_argument("--out", default="results/model_bench.json")
    a = ap.parse_args()

    assert torch.cuda.is_available(), "needs a CUDA GPU"
    dev = torch.cuda.get_device_name(0)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tok = AutoTokenizer.from_pretrained(a.model)
    torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(
        a.model, quantization_config=bnb, device_map="auto", torch_dtype=torch.float16
    )
    res = {"model": a.model, "gpu": dev, "load_gib": gib(torch.cuda.memory_allocated())}

    # Generation
    torch.cuda.reset_peak_memory_stats()
    speeds = []
    for p in PROMPTS:
        ids = tok.apply_chat_template(
            [{"role": "user", "content": p}], add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(model.device)
        t0 = time.perf_counter()
        out = model.generate(**ids, max_new_tokens=a.new_tokens, do_sample=False)
        n = out.shape[1] - ids["input_ids"].shape[1]
        speeds.append(n / (time.perf_counter() - t0))
    res["gen_tokens_per_s"] = round(sum(speeds) / len(speeds), 1)
    res["gen_peak_gib"] = gib(torch.cuda.max_memory_allocated())

    # One QLoRA training step
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True, activation_checkpointing_kwargs={"use_reentrant": False}
    )
    cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, cfg, adapter_name="explainer")
    model.train()  # gradient checkpointing is only active in training mode
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    batch = torch.randint(0, tok.vocab_size, (1, a.seq), device=model.device)
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda", dtype=torch.float16):  # as in train_expert.py
        loss = model(input_ids=batch, labels=batch).loss
    loss.backward()
    opt.step()
    res["train_seq"] = a.seq
    res["train_step_peak_gib"] = gib(torch.cuda.max_memory_allocated())

    # Adapter swap
    model.add_adapter("summariser", cfg)
    t0 = time.perf_counter()
    for name in ["summariser", "explainer"] * 10:
        model.set_adapter(name)
    torch.cuda.synchronize()
    res["adapter_swap_ms"] = round((time.perf_counter() - t0) / 20 * 1000, 2)

    print(json.dumps(res, indent=2))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
