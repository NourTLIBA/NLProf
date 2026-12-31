"""Entry point for a host that runs one Streamlit program, such as Streamlit Community Cloud. See docs/hosting.md.

It starts the grader next to the website. The tutors need a GPU, so they run elsewhere: the website uses
them only when NLPROF_RAG_URL or NLPROF_MOE_URL is set.
"""

import os
import runpy
import subprocess
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
PORT = "8003"
os.environ.setdefault("NLPROF_RAG_URL", "")
os.environ.setdefault("NLPROF_MOE_URL", "")
os.environ.setdefault("NLPROF_GRADER_URL", f"http://127.0.0.1:{PORT}")
os.environ["NLPROF_PUBLIC"] = "1"  # the dashboard stays closed until NLPROF_INSTRUCTOR_CODE is set


@st.cache_resource(show_spinner=False)
def grader() -> subprocess.Popen:
    # Only this computer can reach the grader. Secrets of the website are not passed to it.
    env = {k: v for k, v in os.environ.items() if k != "NLPROF_INSTRUCTOR_CODE"}
    env |= {"NLPROF_GRADER_HOST": "127.0.0.1", "NLPROF_GRADER_PORT": PORT}
    env.setdefault("NLPROF_LLM_PROVIDER", "none")
    return subprocess.Popen([sys.executable, "services/grader/app.py"], cwd=ROOT, env=env)


if os.environ["NLPROF_GRADER_URL"].endswith(f"127.0.0.1:{PORT}") and grader().poll() is not None:
    grader.clear()  # it stopped: start it again
    grader()
runpy.run_path(str(ROOT / "services/frontend/app.py"), run_name="__main__")
