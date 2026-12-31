"""Turn a model answer into Markdown that Streamlit shows correctly."""

import re

CODE = re.compile(r"(```.*?(?:```|\Z)|`[^`\n]*`)", re.DOTALL)
PYTHON = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def markdown(text: str) -> str:
    r"""Rewrite \( \) and \[ \] as $ and $$, outside code. HTML is never enabled, so it is shown as text."""
    parts = CODE.split(text)
    for i in range(0, len(parts), 2):  # the odd parts are code
        parts[i] = re.sub(r"\\\[(.+?)\\\]", lambda m: f"$${m[1]}$$", parts[i], flags=re.DOTALL)
        parts[i] = re.sub(r"\\\((.+?)\\\)", lambda m: f"${m[1].strip()}$", parts[i], flags=re.DOTALL)
    return "".join(parts)


def python_blocks(text: str) -> list[str]:
    return [block.strip() for block in PYTHON.findall(text) if block.strip()]
