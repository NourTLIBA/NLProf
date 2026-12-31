"""Build the archive to submit from the committed files (task 1.5, step N25).

    python tools/build_archive.py [--ref main]      # writes dist/nlprof_<date>_<commit>.zip

Only committed files are included, so local data, models and marks stay out.
The archive is then opened again and checked.
"""

import argparse
import datetime as dt
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEEDED = ("README.md", "docker-compose.yml", "contracts/openapi.yaml", "services/moe/app.py", "services/rag/app.py")
FORBIDDEN = (".env", ".db", ".safetensors", ".lnk")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def problems(archive: Path) -> list[str]:
    with zipfile.ZipFile(archive) as z:
        damaged, names = z.testzip(), {n.removeprefix("nlprof/") for n in z.namelist()}
    found = [f"damaged: {damaged}"] if damaged else []
    found += [f"missing: {n}" for n in NEEDED if n not in names]
    return found + [f"should not be there: {n}" for n in sorted(names) if n.endswith(FORBIDDEN)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="HEAD")
    a = ap.parse_args()
    out = ROOT / "dist" / f"nlprof_{dt.date.today():%Y%m%d}_{git('rev-parse', '--short', a.ref)}.zip"
    out.parent.mkdir(exist_ok=True)
    git("archive", "--format=zip", "--prefix=nlprof/", "-o", str(out), a.ref)
    found = problems(out)
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB)", *found, sep="\n")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
