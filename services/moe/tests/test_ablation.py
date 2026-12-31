import json

import pytest

from services.moe.bench.ablation import CHOICES, load_dev, report, summarise
from services.moe.data_prep.build_expert_sets import EXPERTS


def _row(expert, routed, right, wrong, base):
    return {
        "expert": expert,
        "routed": routed,
        "base": base,
        "loss": {e: right if e == expert else wrong for e in CHOICES},
    }


def test_each_task_has_the_same_weight():
    rows = [_row("explainer", "explainer", 1.0, 3.0, 2.0)] * 3 + [_row("feedback", "explainer", 1.0, 5.0, 2.0)]
    result = summarise(rows)
    assert result["oracle"] == 1.0 and result["base"] == 2.0
    assert result["router"] == pytest.approx((1 + 5) / 2) and result["routing_accuracy"] == 0.75
    assert result["single"]["explainer"] == pytest.approx((1 + 5) / 2)
    assert result["single"]["feedback"] == pytest.approx((3 + 1) / 2)
    assert "(the best one: feedback) | 2.000 |" in report(result, "tiny")


def test_the_same_development_rows_are_drawn_for_every_run(tmp_path):
    for expert in EXPERTS:
        lines = [json.dumps({"messages": [{"role": "user", "content": f"{expert} {i}"}]}) for i in range(9)]
        (tmp_path / f"{expert}_dev.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    rows = load_dev(tmp_path, 3)
    assert [r["expert"] for r in rows] == [e for e in EXPERTS for _ in range(3)]
    assert rows == load_dev(tmp_path, 3)
