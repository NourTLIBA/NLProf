"""Mark multiple choice answers by comparing option letters, without a language model.

A judge model gave full marks to a wrong option in the evaluation of 23 December 2026 (SUB16).
Letters are read only when they are unambiguous. Any other answer goes to the judge as before.
"""

from __future__ import annotations

import re
from typing import Any

_LETTERS = r"[A-H](?:\s*(?:,|;|&|\band\b|\s)\s*[A-H]\b)*"
# The letters must stand alone: "B", "B. 0.006", "A and C", "(B) because ...". "A model that ..." is not a choice.
_CHOICE = re.compile(
    rf"^\W*(?:(?:the\s+)?(?:correct\s+)?(?:answer|option)s?\s*(?:is|are|:)?\s*)?\W*({_LETTERS})"
    r"(?=\W*$|\s*[.):*]|\s*,?\s+(?:because|since)\b|\s+[-\u2013]\s)",
    re.IGNORECASE,
)
_OPTION = re.compile(r"^\s*(?:[-*]\s*)?\(?([A-H])[.):]\s*\S", re.MULTILINE)


def chosen_letters(text: str) -> frozenset[str]:
    """The options named at the start of a text, or an empty set when none is clearly named."""
    match = _CHOICE.match(text)
    if not match:
        return frozenset()
    named = match.group(1)
    if named != named.upper().replace("AND", "and") and not re.fullmatch(r"\W*[a-hA-H]\W*", text):
        return frozenset()  # small letters are accepted only as the whole answer
    return frozenset(re.findall(r"\b[A-H]\b", named.upper().replace("AND", " ")))


def mark_options(item: dict[str, Any], answer: str) -> tuple[float, str] | None:
    """The share of the points and a comment, or None when the letters cannot decide.

    One right option: all or nothing. Several: each wrong choice cancels a right one.
    """
    if item.get("type") != "mcq":
        return None
    offered = frozenset(_OPTION.findall(str(item.get("question_md", ""))))
    key = chosen_letters(str(item.get("reference_answer_md", "")))
    chosen = chosen_letters(answer)
    if not key or not chosen or not (key | chosen) <= offered:
        return None
    if chosen == key:
        return 1.0, "Correct choice."
    if len(key) == 1:
        return 0.0, "This is not the right option." if len(chosen) == 1 else "Only one option is right."
    share = max(0, len(chosen & key) - len(chosen - key)) / len(key)
    return share, f"{len(chosen & key)} of the {len(key)} right options chosen, {len(chosen - key)} wrong."
