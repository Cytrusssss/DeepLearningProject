from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from cassava_demo import config, content, insights_data as data, ui
from cassava_demo.model import available_model_keys

st.title(content.INSIGHTS_TITLE)
st.caption(content.INSIGHTS_INTRO)

model_keys = available_model_keys() or [config.DEFAULT_MODEL_KEY]
default_key = st.session_state.get("model_key", config.DEFAULT_MODEL_KEY)
if default_key not in model_keys:
    default_key = model_keys[0]
selected = st.selectbox(
    "Model shown in overview",
    options=model_keys,
    index=model_keys.index(default_key),
    format_func=lambda k: config.MODELS[k]["short_name"],
)
model_name = config.MODELS[selected]["display_name"]

tab_over, tab_cmp, tab_rob, tab_cls, tab_conf, tab_data = st.tabs(
    ["Overview", "Model comparison", "Robustness", "Per-class and errors", "Confidence vs accuracy", "Data"]
)

df, from_artifacts = data.comparison(selected)
s = data.served_summary(selected, df)

with tab_over:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{s['accuracy']:.1%}", help=content.TIP_ACCURACY)
    c2.metric("Macro-F1", f"{s['macro_f1']:.3f}", help=content.TIP_MACRO_F1)
    c3.metric("ECE", f"{s['ece']:.3f}", help=content.TIP_ECE)
    c4.metric("Parameters", f"{s['params'] / 1e6:.1f} M", help=content.TIP_PARAMS)
    st.caption(f"Test set, {model_name} + TTA + multipliers, file size {s['size_mb']:.0f} MB.")
    st.info(content.OVERVIEW_NOTE.format(name=model_name), icon=":material/info:")

with tab_cmp:
    ui.source_caption(from_artifacts)
    st.markdown(content.COMPARE_NOTE)
    chart_df = df.melt(
        id_vars=["Variant", "Model", "Served"],
        value_vars=["Accuracy", "Macro-F1"],
        var_name="Metric",
        value_name="Score",
    )
    chart = (
        alt.Chart(chart_df)
        .mark_bar()
        .encode(
            y=alt.Y("Variant:N", sort=list(df["Variant"]), title=None),
            x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 1]), title="Score"),
            yOffset="Metric:N",
            color=alt.Color("Metric:N", scale=alt.Scale(range=[ui.MUTED, ui.PRIMARY])),
            tooltip=["Model:N", "Metric:N", alt.Tooltip("Score:Q", format=".3f")],
        )
        .properties(height=22 * len(df) + 40)
    )
    st.altair_chart(chart, width="stretch")
    shown = df.assign(Served=df["Served"].map({True: "selected in this app", False: ""}))
    st.dataframe(
        shown[["Variant", "Model", "Accuracy", "Macro-F1", "ECE", "Val Macro-F1", "Params", "Size (MB)", "Served"]],
        hide_index=True,
        width="stretch",
        column_config={
            "Accuracy": st.column_config.NumberColumn(format="%.3f", help=content.TIP_ACCURACY),
            "Macro-F1": st.column_config.NumberColumn(format="%.3f", help=content.TIP_MACRO_F1),
            "ECE": st.column_config.NumberColumn(format="%.3f", help=content.TIP_ECE),
            "Val Macro-F1": st.column_config.NumberColumn(format="%.3f"),
            "Params": st.column_config.NumberColumn(format="%d", help=content.TIP_PARAMS),
            "Size (MB)": st.column_config.NumberColumn(format="%.1f"),
        },
    )

with tab_rob:
    rob, from_artifacts = data.robustness()
    ui.source_caption(from_artifacts)
    st.markdown(content.ROBUST_NOTE)
    metric = st.radio("Metric", ["Macro-F1", "Accuracy"], horizontal=True)
    order = list(dict.fromkeys(rob["Condition"]))
    rchart = (
        alt.Chart(rob)
        .mark_bar()
        .encode(
            x=alt.X("Condition:N", sort=order, title=None, axis=alt.Axis(labelAngle=-30)),
            y=alt.Y(f"{metric}:Q", scale=alt.Scale(domain=[0, 1])),
            xOffset="Model:N",
            color=alt.Color("Model:N"),
            tooltip=["Model:N", "Condition:N", alt.Tooltip(f"{metric}:Q", format=".3f")],
        )
        .properties(height=320)
    )
    st.altair_chart(rchart, width="stretch")

with tab_cls:
    report = data.best_report()
    if report is None:
        st.info(content.MISSING_REPORT, icon=":material/description:")
    else:
        names = [config.DISPLAY_NAMES.get(n, n) for n in report["class_names"]]
        rows = []
        for folder, name in zip(report["class_names"], names):
            r = report["report"][folder]
            rows.append({"Class": name, "Precision": r["precision"], "Recall": r["recall"], "F1": r["f1-score"], "Test images": int(r["support"])})
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
            column_config={k: st.column_config.NumberColumn(format="%.3f") for k in ("Precision", "Recall", "F1")},
        )
        cm = pd.DataFrame(report["confusion_matrix"], index=names, columns=names)
        norm = cm.div(cm.sum(axis=1), axis=0)
        long = (
            norm.stack()
            .rename("Share")
            .reset_index()
            .rename(columns={"level_0": "True", "level_1": "Predicted"})
            .merge(cm.stack().rename("Images").reset_index().rename(columns={"level_0": "True", "level_1": "Predicted"}))
        )
        heat = alt.Chart(long).mark_rect().encode(
            x=alt.X("Predicted:N", sort=names, axis=alt.Axis(labelAngle=-30)),
            y=alt.Y("True:N", sort=names),
            color=alt.Color("Share:Q", scale=alt.Scale(scheme="greens", domain=[0, 1]), legend=alt.Legend(format=".0%")),
            tooltip=["True:N", "Predicted:N", alt.Tooltip("Share:Q", format=".1%"), "Images:Q"],
        )
        text = alt.Chart(long).mark_text(fontSize=12).encode(
            x=alt.X("Predicted:N", sort=names),
            y=alt.Y("True:N", sort=names),
            text=alt.Text("Share:Q", format=".0%"),
            color=alt.condition("datum.Share > 0.5", alt.value("white"), alt.value("black")),
        )
        st.caption("Confusion matrix: each row sums to 100% of that true class.")
        st.altair_chart((heat + text).properties(height=320), width="stretch")
    pairs, source = data.confusion_pairs()
    st.subheader("Most common mix-ups")
    st.caption(f"Source: {source}.")
    st.dataframe(pairs, hide_index=True, width="stretch")

with tab_conf:
    table, is_exact, source_key = data.abstention(selected)
    st.markdown(content.CONF_NOTE)
    if not is_exact:
        source_name = config.MODELS.get(source_key, {}).get("display_name", source_key)
        st.warning(content.CONF_NOTE_REFERENCE.format(name=source_name))
    base = alt.Chart(table).encode(x=alt.X("threshold:Q", title="Confidence threshold"))
    acc = base.mark_line(point=True, color=ui.PRIMARY).encode(
        y=alt.Y(
            "accuracy_on_accepted:Q",
            title="Accuracy on accepted photos",
            axis=alt.Axis(format="%"),
            scale=alt.Scale(domain=[0.8, 1]),
        ),
        tooltip=["threshold:Q", alt.Tooltip("accuracy_on_accepted:Q", format=".1%"), alt.Tooltip("accepted_pct:Q", format=".1f")],
    )
    st.altair_chart(acc.properties(height=280), width="stretch")
    st.dataframe(
        table.rename(
            columns={
                "threshold": "Confidence at least",
                "accepted_pct": "Photos answered (%)",
                "accuracy_on_accepted": "Accuracy on answered",
            }
        ),
        hide_index=True,
        width="stretch",
        column_config={
            "Photos answered (%)": st.column_config.NumberColumn(format="%.1f"),
            "Accuracy on answered": st.column_config.NumberColumn(format="%.3f"),
        },
    )
    st.caption(
        f"App labels: Confident at {config.THRESH_CONFIDENT:.2f} or more, Uncertain from {config.THRESH_UNCERTAIN:.2f}, Low below that."
    )

with tab_data:
    st.markdown(content.DATA_NOTE)
    dist = data.distribution()
    order = list(dist.groupby("Class")["Images"].sum().sort_values(ascending=False).index)
    dchart = alt.Chart(dist).mark_bar().encode(
        y=alt.Y("Class:N", sort=order, title=None),
        x=alt.X("Images:Q"),
        color=alt.Color("Split:N", sort=["train", "val", "test"]),
        tooltip=["Class:N", "Split:N", "Images:Q"],
    )
    st.altair_chart(dchart.properties(height=240), width="stretch")
    st.caption("21,397 images in total: train 14,977, validation 3,210, test 3,210 (stratified, seed 42).")

ui.footer()
