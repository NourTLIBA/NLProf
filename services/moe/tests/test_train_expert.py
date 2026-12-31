import json

import pytest

from services.moe.model import ExpertModel, find_adapters, load_from_env, without_thinking
from services.moe.train.train_expert import IGNORE, encode, learning_rate, main

TEMPLATE = (
    "{% for m in messages %}<{{ m['role'] }}> {{ m['content'] }} </s>{% endfor %}"
    "{% if add_generation_prompt %}<assistant> {% endif %}"
)
CHAT = [
    {"role": "system", "content": "You are a tutor."},
    {"role": "user", "content": "What is a bigram?"},
    {"role": "assistant", "content": "Two consecutive tokens."},
]


class CharTokenizer:
    """One token per character, enough to check the masking."""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt=False):
        text = "".join(f"<{m['role']}>{m['content']}|" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens):
        return {"input_ids": [ord(c) for c in text]}


def test_only_the_answer_counts_in_the_loss():
    row = encode(CharTokenizer(), CHAT, max_len=500)
    assert len(row["input_ids"]) == len(row["labels"])
    assert "".join(chr(t) for t in row["labels"] if t != IGNORE) == "Two consecutive tokens.|"


def test_long_rows_are_left_out_not_cut():
    assert encode(CharTokenizer(), CHAT, max_len=20) is None


def test_learning_rate_warms_up_then_decays():
    rates = [learning_rate(s, 100, 1.0) for s in range(100)]
    assert rates[0] < rates[4] == max(rates) and rates[-1] < 0.01


def test_real_training_on_a_tiny_model(tmp_path):
    """A tiny random Qwen3 learns one answer on the CPU, and the service model gives that answer back."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")

    words = ["<unk>", "</s>", "<system>", "<user>", "<assistant>"]
    words += sorted({w for m in CHAT for w in m["content"].split()})
    raw = tokenizers.Tokenizer(tokenizers.models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    raw.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="<unk>", eos_token="</s>")
    tok.chat_template = TEMPLATE
    config = transformers.Qwen3Config(
        vocab_size=len(words),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
    )
    torch.manual_seed(0)
    base = tmp_path / "base"
    transformers.Qwen3ForCausalLM(config).save_pretrained(base)
    tok.save_pretrained(base)
    (tmp_path / "data").mkdir()
    for name in ("explainer.jsonl", "explainer_dev.jsonl"):
        (tmp_path / "data" / name).write_text((json.dumps({"messages": CHAT}) + "\n") * 8, encoding="utf-8")

    args = ["--expert", "explainer", "--model", str(base), "--no-4bit", "--lr", "0.02", "--epochs", "30"]
    args += ["--accumulate", "4", "--data", str(tmp_path / "data")]
    report = main([*args, "--out", str(tmp_path / "adapters"), "--results", str(tmp_path / "results")])

    assert len(report["train_loss"]) == 60
    assert report["dev_loss"][-1]["loss"] < report["dev_loss"][0]["loss"] * 0.8
    assert report["saved_step"] == min(report["dev_loss"][1:], key=lambda d: d["loss"])["step"]
    assert json.loads((tmp_path / "results/loss_explainer.json").read_text())["train_rows"] == 8

    model = ExpertModel(str(base), tmp_path / "adapters", limit=8)
    assert model.trained("explainer") and not model.trained("feedback")
    seen, generate = [], model.model.generate

    def spy(**options):
        seen.append(model.model(options["input_ids"]).logits)
        return generate(**options)

    model.model.generate = spy
    for expert in ("explainer", "feedback", "explainer"):
        assert isinstance(model.generate(expert, CHAT[:-1], max_new_tokens=20), str)
    plain = transformers.AutoModelForCausalLM.from_pretrained(base)
    ids = tok.apply_chat_template(CHAT[:-1], add_generation_prompt=True, return_tensors="pt")
    assert torch.allclose(seen[1], plain(ids).logits, atol=1e-4)  # untrained expert: the adapter is switched off
    assert torch.allclose(seen[0], seen[2]) and not torch.allclose(seen[0], seen[1], atol=1e-2)


def test_adapters_must_match_the_base_model(tmp_path):
    (tmp_path / "exercise").mkdir()
    (tmp_path / "exercise/adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "small"}))
    assert find_adapters(tmp_path, "small") == {"exercise": tmp_path / "exercise"}
    assert find_adapters(None, "small") == {}
    with pytest.raises(ValueError, match="trained on small"):
        find_adapters(tmp_path, "large")


def test_only_the_experts_in_use_are_loaded(monkeypatch):
    calls = []
    monkeypatch.setattr("services.moe.model.ExpertModel", lambda *args: calls.append(args))
    monkeypatch.setenv("NLPROF_MOE_MODEL", "small")
    monkeypatch.delenv("NLPROF_MOE_EXPERTS", raising=False)
    load_from_env()
    assert calls[0][3] == ["exercise", "summariser"]  # decision of 31 December 2026
    monkeypatch.setenv("NLPROF_MOE_EXPERTS", "exercise, feedback")
    load_from_env()
    assert calls[1][3] == ["exercise", "feedback"]
    monkeypatch.setenv("NLPROF_MOE_EXPERTS", "poet")
    with pytest.raises(ValueError, match="poet"):
        load_from_env()


def test_thinking_text_is_removed():
    assert without_thinking("<think>\n\n</think>\n\nAnswer") == "Answer"
