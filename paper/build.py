"""Assemble the sections into one Markdown file and one PDF (step R9).

    uv run --with pypandoc_binary --with typst python paper/build.py

The course template was not found in the shared files. When it is, only TITLE and the call to
pandoc change: the sections stay as they are.
"""

import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
TITLE = """---
title: "NLProf: an adaptive tutor for a course on Natural Language Processing"
lang: en
---

"""


def assemble() -> str:
    """Sections in the order of their file names (numbers first, then appendices), references last."""
    names = sorted(p for p in (HERE / "sections").glob("*.md") if p.name != "references.md")
    texts = [p.read_text(encoding="utf-8") for p in [*names, HERE / "sections/references.md"] if p.exists()]
    # The draft notes under the titles are for the team.
    texts = [re.sub(r"^_Draft, .*?_\n", "", t, count=1, flags=re.MULTILINE).strip() for t in texts]
    return TITLE + "\n\n".join(texts) + "\n"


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
