"""The language model behind the MoE service: one base model, one LoRA adapter per expert (task 2.6, step N19).

Configured from the environment:

    NLPROF_MOE_MODEL            Hugging Face id or folder of the base model. Unset: no model is loaded.
    NLPROF_MOE_ADAPTERS         folder with one subfolder per trained expert, as written by train_expert.py
    NLPROF_MOE_EXPERTS          trained experts to use, by default "exercise,summariser"
    NLPROF_MOE_MAX_NEW_TOKENS   upper limit for one answer, useful on a slow machine

With a CUDA GPU the base model is loaded in 4-bit, otherwise in full precision on the CPU.
An expert without an adapter is served by the base model with that expert's system prompt.

Needs: torch, transformers and peft (plus bitsandbytes on a GPU).
"""

import json
import logging
import os
import re
import threading
from contextlib import contextmanager, nullcontext
from pathlib import Path

from services.moe.data_prep.build_expert_sets import EXPERTS

logger = logging.getLogger(__name__)
# The trained explainer and feedback experts gave wrong results (results/moe_4b/samples_review.md),
# so the base model answers for them, even when their adapters are in the folder.
IN_USE = "exercise,summariser"
# The base model is loaded exactly as in the RAG (services/rag/generation.py), so that the comparison is fair.
REVISIONS = {"Qwen/Qwen3-4B-Instruct-2507": "cdbee75f17c01a7cc42f958dc650907174af0554"}
CUT = "\n\n*Answer reached the generation limit; ask a narrower follow-up for completion.*"
# Exercises must differ from one request to the next; the other answers are deterministic.
SAMPLED = {"exercise": {"do_sample": True, "temperature": 0.7, "top_p": 0.8}}


def find_adapters(folder: Path | None, base: str, experts=EXPERTS) -> dict[str, Path]:
    """The trained experts in `folder`. An adapter trained on another base model is an error."""
    found = {}
    for expert in experts if folder else ():
        config = folder / expert / "adapter_config.json"
        if not config.exists():
            continue
        trained_on = json.loads(config.read_text(encoding="utf-8")).get("base_model_name_or_path")
        if trained_on != base:
            raise ValueError(f"the {expert} adapter was trained on {trained_on}, not on {base}")
        found[expert] = folder / expert
    return found


def without_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


class ExpertModel:
    """The object used by service.py: `generate` and `trained`."""

    def __init__(self, base: str, adapters: Path | None = None, limit: int | None = None, experts=EXPERTS):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        paths = find_adapters(adapters, base, experts)
        options = {"dtype": torch.float32}
        if torch.cuda.is_available():
            options = {
                "dtype": torch.float16,
                "device_map": {"": 0},
                "quantization_config": BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.float16,
                ),
            }
        self.base, self.limit = base, limit
        self.tokenizer = AutoTokenizer.from_pretrained(base, revision=REVISIONS.get(base))
        self.model = AutoModelForCausalLM.from_pretrained(base, revision=REVISIONS.get(base), **options)
        for expert, path in paths.items():
            if hasattr(self.model, "peft_config"):
                self.model.load_adapter(str(path), adapter_name=expert)
            else:
                from peft import PeftModel

                self.model = PeftModel.from_pretrained(self.model, str(path), adapter_name=expert)
        self.model.eval()
        self.experts = frozenset(paths)
        self.lock = threading.Lock()  # the active adapter is shared by all requests
        logger.info("Loaded %s with trained experts: %s", base, sorted(paths) or "none")

    def trained(self, expert: str | None) -> bool:
        return expert in self.experts

    @contextmanager
    def using(self, expert: str | None):
        """Activate one expert, or the base model alone when the expert is not trained."""
        with self.lock:
            if self.trained(expert):
                self.model.set_adapter(expert)
            with nullcontext() if self.trained(expert) or not self.experts else self.model.disable_adapter():
                yield

    def generate(self, expert: str, messages: list[dict], max_new_tokens: int) -> str:
        import torch

        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True
        ).to(self.model.device)
        budget = min(max_new_tokens, self.limit or max_new_tokens)
        options = SAMPLED.get(expert, {"do_sample": False, "temperature": None, "top_p": None, "top_k": None})
        with self.using(expert), torch.inference_mode():
            output = self.model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_new_tokens=budget,
                # As in the RAG, no penalty for the base model: it can damage calculations, which repeat numbers.
                repetition_penalty=1.05 if self.trained(expert) else 1.0,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                **options,
            )
        answer = output[0][inputs["input_ids"].shape[1] :]
        text = without_thinking(self.tokenizer.decode(answer, skip_special_tokens=True))
        end = self.model.generation_config.eos_token_id
        cut = len(answer) >= budget and int(answer[-1]) not in (end if isinstance(end, list) else [end])
        return text + CUT if cut and expert != "exercise" else text


def load_from_env() -> ExpertModel | None:
    """The model chosen in the environment, or None when no model is configured."""
    base = os.environ.get("NLPROF_MOE_MODEL", "").strip()
    if not base:
        return None
    adapters = os.environ.get("NLPROF_MOE_ADAPTERS", "").strip()
    limit = os.environ.get("NLPROF_MOE_MAX_NEW_TOKENS", "").strip()
    experts = [e.strip() for e in os.environ.get("NLPROF_MOE_EXPERTS", IN_USE).split(",") if e.strip()]
    if unknown := set(experts) - set(EXPERTS):
        raise ValueError(f"NLPROF_MOE_EXPERTS: unknown experts {sorted(unknown)}")
    return ExpertModel(base, Path(adapters) if adapters else None, int(limit) if limit else None, experts)
