"""Shared confidential-text sanitization utilities for NLProf grader components.

Used by both ``TheoryScorer`` and ``AnswerGuard`` to scrub confidential
reference answers, instructor grading guidelines, exemplars, hidden test
outputs, and untrusted prompt-delimiter tags from student-facing feedback.

Design notes:
- Performs matching against an NFKC + punctuation-normalized view of the text
  while mapping matched spans back to exact original character indices. When no
  confidential content matches, the original student-facing text is preserved
  without unintended Unicode or formatting alterations.
- Lexical/formatting-variant matching is intentionally scoped to literal,
  case, whitespace, Markdown, and Unicode variants; it does not claim to detect
  arbitrary semantic paraphrases.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from typing import Any

MIN_SNIPPET_LENGTH = 4
MIN_SUBPHRASE_LENGTH = 20
WORD_BOUNDARY_MAX_LENGTH = 23

THEORY_PLACEHOLDER = "[instructor reference omitted]"
GUARD_PLACEHOLDER = "[reference material omitted]"

_PUNCT_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
    }
)

_MARKDOWN_FENCE_RE = re.compile(r"```[^\n]*\n?|\n?```")
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MARKDOWN_LINE_PREFIX_RE = re.compile(r"(?m)^\s*(?:#{1,6}\s+|(?:[-*+]|(?:\d+[.)])|>)\s+)")
_MARKDOWN_INLINE_RE = re.compile(r"(\*\*|__|~~|`|\*)")
_TRAILING_PUNCT_RE = re.compile(r"[.!?;:]+$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def normalize_for_matching(text: str) -> str:
    """Normalize text with Unicode NFKC and common typographic punctuation folding."""
    return unicodedata.normalize("NFKC", text).translate(_PUNCT_TRANSLATION)


def strip_markdown_formatting(text: str) -> str:
    """Strip common Markdown syntax to produce a plain-text matching variant."""
    cleaned = _MARKDOWN_FENCE_RE.sub(" ", text)
    cleaned = _MARKDOWN_LINK_RE.sub(r"\1", cleaned)
    cleaned = _MARKDOWN_LINE_PREFIX_RE.sub("", cleaned)
    cleaned = _MARKDOWN_INLINE_RE.sub("", cleaned)
    return cleaned.strip()


def _build_normalized_with_index_map(text: str) -> tuple[str, list[int], list[int]]:
    """Return ``(normalized_text, orig_starts, orig_ends)``.

    Each character at index ``k`` in ``normalized_text`` originates from the
    slice ``text[orig_starts[k]:orig_ends[k]]`` in the original string.
    Combining marks are grouped with their base character so NFKC composition
    and compatibility expansion map cleanly back to original indices.
    """
    norm_parts: list[str] = []
    orig_starts: list[int] = []
    orig_ends: list[int] = []
    i = 0
    n = len(text)
    while i < n:
        j = i + 1
        while j < n and unicodedata.combining(text[j]) != 0:
            j += 1
        cluster = text[i:j]
        norm_cluster = normalize_for_matching(cluster)
        norm_parts.append(norm_cluster)
        for _ in norm_cluster:
            orig_starts.append(i)
            orig_ends.append(j)
        i = j
    return "".join(norm_parts), orig_starts, orig_ends


def _add_variant(snippets: list[str], candidate: str, *, min_len: int) -> None:
    """Add a trimmed candidate and its trailing-punctuation-stripped form if long enough."""
    stripped = candidate.strip()
    if not stripped:
        return
    norm = normalize_for_matching(stripped)
    compact_len = len(re.sub(r"\s+", " ", norm).strip())
    if compact_len >= min_len:
        snippets.append(stripped)

    no_trail = _TRAILING_PUNCT_RE.sub("", stripped).strip()
    if no_trail and no_trail != stripped:
        norm_no_trail = normalize_for_matching(no_trail)
        if len(re.sub(r"\s+", " ", norm_no_trail).strip()) >= min_len:
            snippets.append(no_trail)


def add_confidential_phrases(
    snippets: list[str],
    text: Any,
    *,
    min_full_length: int = MIN_SNIPPET_LENGTH,
    min_subphrase_length: int = MIN_SUBPHRASE_LENGTH,
) -> None:
    """Extract raw, Markdown-stripped, and sentence/line confidential variants."""
    if not isinstance(text, str):
        return
    cleaned = text.strip()
    if not cleaned:
        return

    _add_variant(snippets, cleaned, min_len=min_full_length)
    md_stripped = strip_markdown_formatting(cleaned)
    if md_stripped and md_stripped != cleaned:
        _add_variant(snippets, md_stripped, min_len=min_full_length)

    for source in (cleaned, md_stripped):
        if not source:
            continue
        for line in source.splitlines():
            _add_variant(snippets, line, min_len=min_subphrase_length)
            line_plain = strip_markdown_formatting(line)
            if line_plain and line_plain != line:
                _add_variant(snippets, line_plain, min_len=min_subphrase_length)
        for part in _SENTENCE_SPLIT_RE.split(source):
            _add_variant(snippets, part, min_len=min_subphrase_length)
            part_plain = strip_markdown_formatting(part)
            if part_plain and part_plain != part:
                _add_variant(snippets, part_plain, min_len=min_subphrase_length)


def prepare_confidential_snippets(raw_snippets: Iterable[str]) -> list[str]:
    """Deduplicate confidential snippets and order longest-first by normalized length."""
    deduped: dict[str, tuple[int, str]] = {}
    for item in raw_snippets:
        if not isinstance(item, str):
            continue
        cleaned = item.strip()
        if not cleaned:
            continue
        norm = re.sub(r"\s+", " ", normalize_for_matching(cleaned)).strip()
        if len(norm) < MIN_SNIPPET_LENGTH:
            continue
        key = norm.casefold()
        existing = deduped.get(key)
        if existing is None or len(cleaned) > len(existing[1]):
            deduped[key] = (len(norm), cleaned)

    ordered = sorted(
        deduped.values(),
        key=lambda pair: (pair[0], len(pair[1])),
        reverse=True,
    )
    return [snippet for _, snippet in ordered]


def _compile_snippet_pattern(snippet: str) -> re.Pattern[str] | None:
    """Build a case-insensitive, whitespace/Markdown-tolerant regex for a snippet."""
    norm = re.sub(r"\s+", " ", normalize_for_matching(snippet)).strip()
    if len(norm) < MIN_SNIPPET_LENGTH:
        return None

    tokens = norm.split(" ")
    if not tokens:
        return None

    body = r"[*_`~]{0,3}\s+[*_`~]{0,3}".join(re.escape(tok) for tok in tokens)

    # Apply word boundaries on alphanumeric edges for short snippets (4..23 chars)
    # so short keys do not corrupt unrelated ordinary words.
    prefix = ""
    suffix = ""
    if len(norm) <= WORD_BOUNDARY_MAX_LENGTH:
        if norm[0].isalnum() or norm[0] == "_":
            prefix = r"(?<!\w)"
        if norm[-1].isalnum() or norm[-1] == "_":
            suffix = r"(?!\w)"

    return re.compile(f"{prefix}{body}{suffix}", flags=re.IGNORECASE)


def _replace_pattern_preserving_original(
    text: str,
    pattern: re.Pattern[str],
    replacement: str,
) -> str:
    """Apply ``pattern`` against normalized text and splice replacements into ``text``."""
    if not text:
        return text
    norm_text, orig_starts, orig_ends = _build_normalized_with_index_map(text)
    if not norm_text:
        return text

    spans: list[tuple[int, int]] = []
    for match in pattern.finditer(norm_text):
        start_idx, end_idx = match.span()
        if start_idx >= end_idx:
            continue
        o_start = orig_starts[start_idx]
        o_end = orig_ends[end_idx - 1]
        if spans and o_start <= spans[-1][1]:
            prev_start, prev_end = spans[-1]
            spans[-1] = (prev_start, max(prev_end, o_end))
        else:
            spans.append((o_start, o_end))

    if not spans:
        return text

    out_parts: list[str] = []
    cursor = 0
    for o_start, o_end in spans:
        out_parts.append(text[cursor:o_start])
        out_parts.append(replacement)
        cursor = o_end
    out_parts.append(text[cursor:])
    return "".join(out_parts)


def sanitize_text(
    text: str,
    confidential_snippets: Sequence[str],
    nonce: str = "",
    *,
    placeholder: str = THEORY_PLACEHOLDER,
    tag_replacements: Sequence[tuple[str, str]] = (),
) -> str:
    """Scrub confidential snippets, nonces, and prompt-delimiter tags from student text.

    Preserves the original string untouched (aside from outer whitespace
    stripping) whenever no confidential content, nonce, or delimiter tag matches.
    """
    sanitized = text.replace(nonce, "[redacted]") if nonce else text

    for tag, tag_placeholder in tag_replacements:
        if tag:
            tag_re = re.compile(re.escape(tag), flags=re.IGNORECASE)
            sanitized = tag_re.sub(tag_placeholder, sanitized)

    for snippet in prepare_confidential_snippets(confidential_snippets):
        pattern = _compile_snippet_pattern(snippet)
        if pattern is None:
            continue
        sanitized = _replace_pattern_preserving_original(
            sanitized, pattern, placeholder
        )

    return sanitized.strip()


def sanitize_list(
    items: Sequence[str],
    confidential_snippets: Sequence[str],
    nonce: str = "",
    *,
    placeholder: str = THEORY_PLACEHOLDER,
    tag_replacements: Sequence[tuple[str, str]] = (),
) -> tuple[str, ...]:
    """Sanitize a sequence of student-facing strings, dropping empty results."""
    cleaned_items: list[str] = []
    for item in items:
        cleaned = sanitize_text(
            item,
            confidential_snippets,
            nonce,
            placeholder=placeholder,
            tag_replacements=tag_replacements,
        )
        if cleaned:
            cleaned_items.append(cleaned)
    return tuple(cleaned_items)


def sanitize_value(
    value: Any,
    confidential_snippets: Sequence[str],
    nonce: str = "",
    *,
    placeholder: str = THEORY_PLACEHOLDER,
    tag_replacements: Sequence[tuple[str, str]] = (),
) -> Any:
    """Recursively sanitize student-facing strings inside nested lists, tuples, and dicts."""
    if isinstance(value, str):
        return sanitize_text(
            value,
            confidential_snippets,
            nonce,
            placeholder=placeholder,
            tag_replacements=tag_replacements,
        )
    if isinstance(value, list):
        return [
            sanitize_value(
                entry,
                confidential_snippets,
                nonce,
                placeholder=placeholder,
                tag_replacements=tag_replacements,
            )
            for entry in value
        ]
    if isinstance(value, tuple):
        return tuple(
            sanitize_value(
                entry,
                confidential_snippets,
                nonce,
                placeholder=placeholder,
                tag_replacements=tag_replacements,
            )
            for entry in value
        )
    if isinstance(value, dict):
        return {
            key: sanitize_value(
                val,
                confidential_snippets,
                nonce,
                placeholder=placeholder,
                tag_replacements=tag_replacements,
            )
            for key, val in value.items()
        }
    return value
