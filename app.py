import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st  # noqa: E402

from cassava_demo import content  # noqa: E402

st.set_page_config(page_title=content.APP_TITLE, page_icon=content.APP_ICON, layout="wide")

pages = [
    st.Page("views/diagnose.py", title="Diagnose", icon=":material/search:", default=True),
    st.Page("views/insights.py", title="Model insights", icon=":material/monitoring:", url_path="insights"),
    st.Page("views/about.py", title="About", icon=":material/info:", url_path="about"),
]
st.navigation(pages).run()
