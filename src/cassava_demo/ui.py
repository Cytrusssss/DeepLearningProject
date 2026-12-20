from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from . import content

PRIMARY = "#2E7D32"
MUTED = "#9AA5A0"


def footer() -> None:
    st.divider()
    st.caption(content.DISCLAIMER)


def status_badge(status: str) -> None:
    label, icon, text = content.STATUS[status]
    box = {"confident": st.success, "uncertain": st.warning, "low": st.error}[status]
    box(f"**{label}**. {text}", icon=icon)


def probability_chart(probs: dict, top1: str) -> alt.Chart:
    df = pd.DataFrame({"Disease": list(probs), "Probability": [float(v) for v in probs.values()]})
    df["Top"] = df["Disease"] == top1
    base = alt.Chart(df).encode(
        y=alt.Y("Disease:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
        x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1.05]), axis=alt.Axis(format="%", tickCount=5), title="Probability"),
    )
    bars = base.mark_bar().encode(
        color=alt.condition("datum.Top", alt.value(PRIMARY), alt.value(MUTED)),
        tooltip=["Disease:N", alt.Tooltip("Probability:Q", format=".1%")],
    )
    labels = base.mark_text(align="left", dx=4).encode(text=alt.Text("Probability:Q", format=".1%"))
    return (bars + labels).properties(height=42 * len(df) + 30)


def close_call_text(probs: dict) -> str | None:
    (a, pa), (b, pb) = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:2]
    return content.CLOSE_CALL.format(a=a, b=b, pa=pa, pb=pb) if pa - pb < 0.15 else None


def disease_info(name: str) -> None:
    info = content.DISEASES[name]
    with st.expander(f"About {name}"):
        st.markdown(f"**What it is.** {info['summary']}")
        st.markdown(f"**What it looks like.** {info['symptoms']}")
        st.markdown(f"**What to do next.** {content.NEXT_STEPS_HEALTHY if name == 'Healthy' else content.NEXT_STEPS}")
        st.caption("Background reading: FAO and IITA cassava disease guides.")


def source_caption(from_artifacts: bool) -> None:
    st.caption(content.SRC_ARTIFACTS if from_artifacts else content.SRC_BUILTIN)
