"""Train one expert: a QLoRA adapter on the shared base model (tasks 2.4 and 2.5).

    python -m services.moe.train.train_expert --expert explainer --max-steps 10   # quick check
    python -m services.moe.train.train_expert --expert explainer                  # full run

Reads services/moe/data/experts/<expert>.jsonl and <expert>_dev.jsonl. Writes the
adapter of the epoch with the lowest dev loss to <out>/<expert>/ and the loss curve to results/loss_<expert>.json.
Only the assistant's answer counts in the loss. Rows longer than --max-len are
left out, because a cut answer would teach the model to stop halfway.

Needs a CUDA GPU (or --no-4bit with a tiny model, for tests) and requirements.txt
in this folder.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

from services.moe.data_prep.build_expert_sets import EXPERTS, read_jsonl

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
IGNORE = -100


def encode(tokenizer, messages: list[dict], max_len: int) -> dict | None:
    """Token ids and labels for one conversation, or None when it is too long."""
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages, tokenize=False)
    if not full.startswith(prompt):
        raise ValueError("the chat template changes the prompt when the answer is added")
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(full[len(prompt) :], add_special_tokens=False)["input_ids"]
    if len(prompt_ids) + len(answer_ids) > max_len:
        return None
    return {"input_ids": prompt_ids + answer_ids, "labels": [IGNORE] * len(prompt_ids) + answer_ids}


def load_rows(path: Path, tokenizer, max_len: int) -> tuple[list[dict], int]:
    rows = [encode(tokenizer, r["messages"], max_len) for r in read_jsonl([path])] if path.exists() else []
    kept = [r for r in rows if r]
    return kept, len(rows) - len(kept)


def learning_rate(step: int, total: int, peak: float) -> float:
    """Linear warm-up over the first 5% of steps, then cosine decay."""
    warmup = max(1, total // 20)
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert", choices=EXPERTS, required=True)
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--data", default="services/moe/data/experts")
    ap.add_argument("--out", default="adapters")
    ap.add_argument("--results", default="results")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=None, help="stop after this many optimiser steps")
    ap.add_argument("--accumulate", type=int, default=8, help="examples per optimiser step")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--push", default=None, metavar="USER/REPO", help="upload to a private Hugging Face repo")
    return ap.parse_args(argv)


def main(argv=None) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    a = parse_args(argv)
    cuda = torch.cuda.is_available()
    if not cuda and not a.no_4bit:
        raise SystemExit("4-bit training needs a CUDA GPU")
    random.seed(a.seed)
    torch.manual_seed(a.seed)

    tokenizer = AutoTokenizer.from_pretrained(a.model)
    train, dropped = load_rows(Path(a.data) / f"{a.expert}.jsonl", tokenizer, a.max_len)
    dev, dev_dropped = load_rows(Path(a.data) / f"{a.expert}_dev.jsonl", tokenizer, a.max_len)
    if not train:
        raise SystemExit(f"no training rows for {a.expert}: run build_expert_sets.py first")
    print(f"{a.expert}: {len(train)} train rows ({dropped} too long), {len(dev)} dev rows ({dev_dropped} too long)")

    options = {}
    if not a.no_4bit:
        options["device_map"] = {"": 0}
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(a.model, **options)
    if a.no_4bit:
        model.to("cuda" if cuda else "cpu")
    else:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True, activation_checkpointing_kwargs={"use_reentrant": False}
        )
    model.config.use_cache = False
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM", target_modules=TARGETS)
    model = get_peft_model(model, lora)
    weights = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(weights, lr=a.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)  # fp16 only: a T4 has no bf16

    def loss_of(row):
        ids = torch.tensor([row["input_ids"]], device=model.device)
        labels = torch.tensor([row["labels"]], device=model.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            return model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels).loss

    def dev_loss():
        if not dev:
            return None
        model.eval()
        with torch.no_grad():
            value = sum(loss_of(r).item() for r in dev) / len(dev)
        model.train()
        return round(value, 4)

    per_epoch = math.ceil(len(train) / a.accumulate)
    total = min(a.max_steps or math.inf, per_epoch * a.epochs)
    curve, dev_curve, step, start = [], [{"step": 0, "loss": dev_loss()}], 0, time.time()
    adapter = Path(a.out) / a.expert
    best = saved_step = None
    model.train()
    while step < total:
        order = random.sample(train, len(train))
        for i in range(0, len(order), a.accumulate):
            batch = order[i : i + a.accumulate]
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, total, a.lr)
            losses = []
            for row in batch:
                loss = loss_of(row)
                scaler.scale(loss / len(batch)).backward()
                losses.append(loss.item())
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(weights, 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            curve.append(round(sum(losses) / len(losses), 4))
            if step % 10 == 0 or step == total:
                print(f"step {step}/{total}  loss {curve[-1]}  {time.time() - start:.0f} s", flush=True)
            if step == total:
                break
        value = dev_loss()
        dev_curve.append({"step": step, "loss": value})
        if value is None or best is None or value < best:  # keep the best epoch, later ones overfit
            model.save_pretrained(adapter)
            best, saved_step = value, step
    tokenizer.save_pretrained(adapter)
    report = {
        "expert": a.expert,
        "base_model": a.model,
        "settings": {k: getattr(a, k) for k in ("epochs", "max_steps", "accumulate", "lr", "max_len", "seed")},
        "train_rows": len(train),
        "train_rows_too_long": dropped,
        "dev_rows": len(dev),
        "minutes": round((time.time() - start) / 60, 1),
        "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None,
        "train_loss": curve,
        "dev_loss": dev_curve,
        "saved_step": saved_step,
    }
    results = Path(a.results)
    results.mkdir(parents=True, exist_ok=True)
    (results / f"loss_{a.expert}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("dev loss:", " -> ".join(str(d["loss"]) for d in dev_curve))
    if a.push:
        model.push_to_hub(a.push, private=True)
    return report


if __name__ == "__main__":
    main()
