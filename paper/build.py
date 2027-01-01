"""Assemble the sections into one Markdown file and one PDF (step R9).

    uv run --with pypandoc_binary --with typst python paper/build.py

The course template was not found in the shared files. When it is, only TITLE and the call to
pandoc change: the sections stay as they are.
"""

import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TITLE = """---
title: "NLProf: an adaptive tutor for a course on Natural Language Processing"
lang: en
---

"""


def include(text: str) -> str:
    """`@include FILE` copies a result file, `@figure FILE CAPTION` shows a picture. Paths start at the repository."""

    def table(m):
        path = ROOT / m[1]
        return path.read_text(encoding="utf-8").strip() if path.exists() else "**Results to add.**"

    def picture(m):
        path = ROOT / m[1]
        if not path.exists():
            return ""
        shutil.copy(path, HERE / "build" / path.name)
        return f"![{m[2]}]({path.name}){{width=90%}}"

    text = re.sub(r"^@include (\S+)$", table, text, flags=re.MULTILINE)
    return re.sub(r"^@figure (\S+) (.+)$", picture, text, flags=re.MULTILINE)


def assemble() -> str:
    """Sections in the order of their file names (numbers first, then appendices), references last."""
    names = sorted(p for p in (HERE / "sections").glob("*.md") if p.name != "references.md")
    texts = [p.read_text(encoding="utf-8") for p in [*names, HERE / "sections/references.md"] if p.exists()]
    # The draft notes under the titles are for the team.
    texts = [re.sub(r"^_Draft, .*?_\n", "", t, count=1, flags=re.MULTILINE).strip() for t in texts]
    return TITLE + include("\n\n".join(texts)) + "\n"


def main():
    import pypandoc
    import typst

    out = HERE / "build"
    out.mkdir(exist_ok=True)
    (out / "nlprof.md").write_text(assemble(), encoding="utf-8")
    pypandoc.convert_file(
        str(out / "nlprof.md"),
        "typst",
        outputfile=str(out / "nlprof.typ"),
        extra_args=["--standalone", "--number-sections", "-V", "papersize=a4", "-V", "fontsize=10.5pt"],
    )
    typst.compile(str(out / "nlprof.typ"), output=str(out / "nlprof.pdf"))
    print(out / "nlprof.pdf")


if __name__ == "__main__":
    sys.exit(main())
