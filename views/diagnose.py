from __future__ import annotations

import json

import streamlit as st

from cassava_demo import config, content, quality, samples, ui
from cassava_demo.inference import Prediction, open_image, predict
from cassava_demo.model import available_model_keys, load_bundle

S = st.session_state


@st.cache_data(show_spinner=False, max_entries=64)
def cached_predict(image_bytes: bytes, tta: bool, calibrate: bool, model_key: str) -> Prediction:
    return predict(image_bytes, tta=tta, calibrate=calibrate, model_key=model_key)


@st.cache_data(show_spinner=False, max_entries=32)
def cached_cam(image_bytes: bytes, class_index: int, title: str, model_key: str) -> bytes:
    from cassava_demo.explain import explain_image

    return explain_image(load_bundle(model_key), image_bytes, class_index, title)


def _init_state() -> None:
    S.setdefault("nonce", 0)
    S.setdefault("seen", {})
    S.setdefault("image", None)
    S.setdefault("prediction", None)
    S.setdefault("run", False)
    S.setdefault("model_key", config.DEFAULT_MODEL_KEY)


def _set_image(data: bytes, source: str, true_label: str | None = None, auto_run: bool = False) -> bool:
    try:
        open_image(data)
    except ValueError:
        st.error(content.ERR_BAD_IMAGE)
        return False
    S.image = {"bytes": data, "source": source, "true_label": true_label}
    S.prediction = None
    S.run = auto_run
    return True


def _clear() -> None:
    S.nonce += 1
    S.seen = {}
    S.image = None
    S.prediction = None
    S.run = False


def _use_sample(sample: samples.Sample) -> None:
    if _set_image(sample.path.read_bytes(), f"sample:{sample.path.name}", sample.label, auto_run=True):
        st.toast(content.TOAST_SAMPLE, icon=":material/image:")


def _ingest(kind: str, uploaded) -> None:
    if uploaded is None or S.seen.get(kind) == uploaded.file_id:
        return
    S.seen[kind] = uploaded.file_id
    data = uploaded.getvalue()
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        st.error(content.ERR_TOO_BIG.format(mb=config.MAX_UPLOAD_MB))
        return
    _set_image(data, kind)


st.title(content.DIAGNOSE_TITLE)
st.caption(content.TAGLINE)
_init_state()

model_keys = available_model_keys() or [config.DEFAULT_MODEL_KEY]
if S.model_key not in model_keys:
    S.model_key = model_keys[0]

left, right = st.columns(2, gap="large")

with left:
    selected = st.selectbox(
        "Model",
        options=model_keys,
        format_func=lambda k: config.MODELS[k]["short_name"],
        key="model_key",
        help="Switch between the available exported models.",
    )
    st.caption(f"Active model: {config.MODELS[selected]['display_name']}")

    try:
        with st.spinner("Loading the model..."):
            bundle = load_bundle(selected)
    except config.ArtifactError as err:
        st.error(f"{content.ERR_MODEL} {err}")
        st.info(content.ERR_ARTIFACT_HINT)
        ui.footer()
        st.stop()

    tab_upload, tab_camera, tab_samples = st.tabs([content.TAB_UPLOAD, content.TAB_CAMERA, content.TAB_SAMPLES])
    with tab_upload:
        _ingest("upload", st.file_uploader(content.UPLOAD_LABEL, type=config.ALLOWED_TYPES, key=f"upload_{S.nonce}"))
    with tab_camera:
        _ingest("camera", st.camera_input(content.CAMERA_LABEL, key=f"camera_{S.nonce}", help=content.CAMERA_HELP))
    with tab_samples:
        items = samples.list_samples(per_class=2)
        if not items:
            st.info(content.NO_SAMPLES)
        for row_start in range(0, len(items), 5):
            row = list(enumerate(items[row_start : row_start + 5], start=row_start + 1))
            for col, (index, sample) in zip(st.columns(5), row):
                with col:
                    st.image(sample.path.read_bytes(), caption=f"Sample {index}")
                    st.button("Use", key=f"sample_{sample.folder}_{sample.path.name}", on_click=_use_sample, args=(sample,))

    image = S.image
    if image is not None:
        st.image(image["bytes"], caption="Selected photo")
        for hint in quality.assess(open_image(image["bytes"])):
            st.warning(hint, icon=":material/photo_camera:")

    with st.expander(content.SETTINGS_TITLE):
        st.toggle(content.TTA_LABEL, value=True, key="tta", help=content.TTA_HELP)
        st.toggle(content.CALIBRATE_LABEL, value=True, key="calibrate", help=content.CALIBRATE_HELP)

    analyse_clicked = st.button(content.BTN_ANALYSE, type="primary", disabled=image is None, width="stretch")
    st.button(content.BTN_CLEAR, on_click=_clear, disabled=image is None, width="stretch")
    with st.expander(content.PHOTO_TIPS_TITLE):
        st.markdown(content.PHOTO_TIPS)

with right:
    image = S.image
    if image is None:
        st.info(content.EMPTY_STATE, icon=":material/photo_library:")
    else:
        use_tta, use_cal = bool(S.tta), bool(S.calibrate)
        pred: Prediction | None = S.prediction
        settings_changed = pred is not None and (pred.tta, pred.calibrated, pred.model_version) != (
            use_tta,
            use_cal,
            bundle.model_version,
        )
        if S.run or analyse_clicked or settings_changed:
            with st.status("Analysing photo...", expanded=True) as status:
                st.write("Preparing image...")
                st.write("Running the model on 4 views..." if use_tta else "Running the model...")
                try:
                    pred = cached_predict(image["bytes"], use_tta, use_cal, selected)
                except ValueError:
                    status.update(label="Analysis failed", state="error")
                    st.error(content.ERR_BAD_IMAGE)
                    pred = None
                else:
                    st.write("Calibrating the result..." if use_cal else "Done.")
                    status.update(label=f"Done in {pred.latency_s:.1f} s", state="complete", expanded=False)
            if settings_changed and pred is not None:
                st.toast(content.SETTINGS_CHANGED, icon=":material/refresh:")
            S.prediction, S.run = pred, False

        pred = S.prediction
        if pred is None:
            st.info("Press **Analyse photo** to run the model.", icon=":material/play_arrow:")
        else:
            with st.container(border=True):
                st.caption("The model suggests")
                st.subheader(pred.top1)
                c1, c2 = st.columns(2)
                c1.metric("Confidence", f"{pred.confidence:.1%}")
                c2.metric("Time", f"{pred.latency_s:.1f} s")
                ui.status_badge(pred.status)
                st.caption(
                    f"Model {pred.model_name} · TTA {'on' if pred.tta else 'off'} · "
                    f"calibration {'on' if pred.calibrated else 'off'} · {pred.model_version}"
                )
            note = ui.close_call_text(pred.probs)
            if note:
                st.info(note, icon=":material/compare_arrows:")
            st.altair_chart(ui.probability_chart(pred.probs, pred.top1), width="stretch")

            truth = image["true_label"]
            if truth:
                msg = content.GROUND_TRUTH_HIT if truth == pred.top1 else content.GROUND_TRUTH_MISS
                (st.success if truth == pred.top1 else st.warning)(msg.format(label=truth))

            ui.disease_info(pred.top1)

            if st.toggle(content.SHOW_CAM, key="show_cam", help=content.CAM_HELP):
                if bundle.feature_model is None:
                    st.info(content.CAM_UNAVAILABLE)
                else:
                    with st.spinner("Computing the heatmap..."):
                        png = cached_cam(image["bytes"], pred.top1_index, f"Predicted: {pred.top1} ({pred.confidence:.0%})", selected)
                    st.image(png, caption=content.CAM_CAPTION)
                    st.download_button(content.BTN_DOWNLOAD_CAM, png, file_name="gradcam.png", mime="image/png")

            st.download_button(
                content.BTN_DOWNLOAD_JSON,
                json.dumps(pred.to_json_dict(), indent=2),
                file_name="prediction.json",
                mime="application/json",
            )

ui.footer()
