"""NLProf website (WBS 7). Run from the repository root:

streamlit run services/frontend/app.py
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import streamlit as st

ROOT = str(Path(__file__).resolve().parents[2])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from services.frontend import api  # noqa: E402
from services.frontend.views import chat, dashboard, exercises, home, quiz  # noqa: E402


@st.cache_data(ttl=20, show_spinner=False)
def status() -> dict[str, str | None]:
    with ThreadPoolExecutor() as pool:
        return dict(zip(api.URLS, pool.map(api.health, api.URLS), strict=True))


st.set_page_config(page_title="NLProf", page_icon=":material/school:", layout="centered")
PAGES = [
    st.Page(chat.page, title="Chat", icon=":material/forum:", url_path="chat"),
    st.Page(exercises.page, title="Exercises", icon=":material/edit_note:", url_path="exercises"),
    st.Page(quiz.page, title="Quiz", icon=":material/quiz:", url_path="quiz"),
    st.Page(dashboard.page, title="Dashboard", icon=":material/monitoring:", url_path="dashboard"),
]


def start() -> None:
    home.page(*PAGES)


page = st.navigation([st.Page(start, title="Home", icon=":material/home:", default=True), *PAGES])
with st.sidebar:
    label = "Your nickname" if os.environ.get("NLPROF_PUBLIC") else "Your name or student number"
    st.text_input(label, key="student", placeholder="Needed to save your marks", max_chars=60)
    services = st.expander("Services")
page.run()
with services:  # last, so that a slow service does not delay the page
    for name, version in status().items():
        if not api.connected(name):
            st.markdown(f":gray[●] {api.TITLES[name]}: not on this site")
        elif version is None:
            st.markdown(f":red[●] {api.TITLES[name]}: offline")
        elif "mock" in version:
            st.markdown(f":orange[●] {api.TITLES[name]}: test server, fixed answers")
        else:
            st.markdown(f":green[●] {api.TITLES[name]}: running")
