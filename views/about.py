from __future__ import annotations

import streamlit as st

from cassava_demo import config, content, ui
from cassava_demo.model import available_model_keys

st.title(content.ABOUT_TITLE)
st.markdown(content.ABOUT_BODY)
st.subheader("Available models")
keys = available_model_keys() or [config.DEFAULT_MODEL_KEY]
for key in keys:
    m = config.MODELS[key]
    st.markdown(f"- **{m['short_name']}** (`{m['model_file']}`)")
st.subheader("Limitations")
st.markdown(content.LIMITATIONS)
st.subheader("Credits")
st.markdown(content.CREDITS)
st.caption(f"Default model version: `{config.SERVED['model_version']}`")
ui.footer()
