import pytest

from services.moe.bench.ablation import CHOICES, report, summarise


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
