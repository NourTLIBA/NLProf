"""Compare ways of choosing the expert, by the loss on development answers (task 2.7, step N21).

Every development row is scored under every expert (its adapter and its system prompt). From that
matrix we read the loss with the right expert (oracle), with the expert chosen by the router, and
with one single expert for everything. The base model with the right prompt shows what training adds.

    NLPROF_MOE_MODEL=... NLPROF_MOE_ADAPTERS=... python -m services.moe.bench.ablation [--rows 12]

A lower loss means that the model finds the reference answer more likely. It does not prove that the
answers it writes are better: that needs the evaluation harness (task 5.7).
"""

import argparse
import json
import os
import random
from pathlib import Path

from services.moe.data_prep.build_expert_sets import EXPERTS, read_jsonl
from services.moe.model import load_from_env
from services.moe.router.router import Router
from services.moe.service import EXPERT_OF_TASK, PROMPTS
from services.moe.train.train_expert import encode

CHOICES = (*EXPERTS, "general")


def load_dev(folder: Path, n: int, seed: int = 0) -> list[dict]:
    rows = []
    for expert in EXPERTS:
        found = list(read_jsonl([folder / f"{expert}_dev.jsonl"]))
        random.Random(seed).shuffle(found)
        rows += [{"expert": expert, "messages": r["messages"]} for r in found[:n]]
    return rows


def with_prompt(messages: list[dict], expert: str) -> list[dict]:
    return [{"role": "system", "content": PROMPTS[expert]}, *messages[1:]]


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def summarise(rows: list[dict]) -> dict:
    """`rows`: {"expert", "routed", "base", "loss": {expert: loss}}. Averages give each task the same weight."""
    tasks = [e for e in EXPERTS if any(r["expert"] == e for r in rows)]

    def score(pick) -> float:
        return round(mean(mean(pick(r) for r in rows if r["expert"] == t) for t in tasks), 4)

    return {
        "rows": {t: sum(r["expert"] == t for r in rows) for t in tasks},
        "matrix": {
            t: {e: round(mean(r["loss"][e] for r in rows if r["expert"] == t), 4) for e in CHOICES} for t in tasks
        },
        "routing_accuracy": round(mean(r["routed"] == r["expert"] for r in rows), 4),
        "oracle": score(lambda r: r["loss"][r["expert"]]),
        "router": score(lambda r: r["loss"][r["routed"]]),
        "single": {e: score(lambda r, e=e: r["loss"][e]) for e in EXPERTS},
        "base": score(lambda r: r["base"]),
    }


def report(result: dict, model: str) -> str:
    single = min(result["single"], key=result["single"].get)
    right = f"{result['routing_accuracy']:.0%} right on these rows"
    names = {**{e: e for e in CHOICES}, "general": "base model, general prompt"}
    return "\n".join(
        [
            "# Choosing the expert: router, oracle or a single adapter (task 2.7)",
            "",
            f"Model: `{model}`. Development rows for each task: {result['rows']}.",
            "Values are the average loss per answer token; lower is better. Each task has the same weight.",
            "",
            "| How the expert is chosen | Loss |",
            "|---|---|",
            f"| Always the right expert (oracle) | {result['oracle']:.3f} |",
            f"| Expert chosen by the router ({right}) | {result['router']:.3f} |",
            f"| One expert for everything (the best one: {single}) | {result['single'][single]:.3f} |",
            f"| No training: base model with the right prompt | {result['base']:.3f} |",
            "",
            "Loss of each expert (columns) on each task (rows):",
            "",
            "| | " + " | ".join(names[e] for e in CHOICES) + " |",
            "|---" * (len(CHOICES) + 1) + "|",
            *(
                f"| **{t}** | " + " | ".join(f"{row[e]:.3f}" for e in CHOICES) + " |"
                for t, row in result["matrix"].items()
            ),
            "",
            "**Limits.** A loss is not a mark: it says how likely the reference answer is for the model, not whether "
            "the answers it writes are right. The single expert was trained on one task; an adapter trained on all "
            "tasks together was not tried. The rows are few, and their requests come from templates.",
            "",
        ]
    )


def main():
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="services/moe/data/experts")
    ap.add_argument("--rows", type=int, default=12, help="development rows for each task")
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--out", default="results/moe_ablation")
    a = ap.parse_args()
    os.environ.setdefault("NLPROF_MOE_EXPERTS", ",".join(EXPERTS))  # the comparison needs all four
    llm, router = load_from_env(), Router.load()
    if llm is None or not all(map(llm.trained, EXPERTS)):
        raise SystemExit("set NLPROF_MOE_MODEL and NLPROF_MOE_ADAPTERS, with the four trained experts")

    def loss(messages, adapter: str | None) -> float | None:
        row = encode(llm.tokenizer, messages, a.max_len)
        if row is None:
            return None
        ids, labels = (torch.tensor([row[k]], device=llm.model.device) for k in ("input_ids", "labels"))
        with torch.no_grad(), llm.using(adapter):
            return llm.model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels).loss.item()

    rows = []
    for r in load_dev(Path(a.data), a.rows):
        losses = {e: loss(with_prompt(r["messages"], e), None if e == "general" else e) for e in CHOICES}
        base = loss(with_prompt(r["messages"], r["expert"]), None)
        if base is None or None in losses.values():
            continue
        routed = EXPERT_OF_TASK[router.route(r["messages"][1]["content"])[0]]
        rows.append({"expert": r["expert"], "routed": routed, "base": base, "loss": losses})
        print(len(rows), r["expert"], "->", routed, flush=True)
    result = {"model": llm.base, **summarise(rows), "per_row": rows}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    out.with_suffix(".md").write_text(report(result, llm.base), encoding="utf-8")
    print(report(result, llm.base))


if __name__ == "__main__":
    main()
