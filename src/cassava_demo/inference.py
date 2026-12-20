from __future__ import annotations

import io
import time
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
from PIL import Image

from . import config
from .model import Bundle, load_bundle

Status = Literal["confident", "uncertain", "low"]


@dataclass(frozen=True)
class Prediction:
    probs: dict
    top1: str
    top1_index: int
    confidence: float
    status: str
    tta: bool
    calibrated: bool
    latency_s: float
    model_version: str
    model_name: str

    def to_json_dict(self) -> dict:
        d = asdict(self)
        d["probs"] = {k: round(float(v), 6) for k, v in self.probs.items()}
        d["confidence"] = round(float(self.confidence), 6)
        d["latency_s"] = round(float(self.latency_s), 3)
        return d


def status_for(confidence: float) -> Status:
    if confidence >= config.THRESH_CONFIDENT:
        return "confident"
    if confidence >= config.THRESH_UNCERTAIN:
        return "uncertain"
    return "low"


def tta_views(x: np.ndarray) -> np.ndarray:
    return np.concatenate([x, x[:, :, ::-1], x[:, ::-1], x[:, ::-1, ::-1]], axis=0)


def apply_multipliers(p: np.ndarray, multipliers: np.ndarray) -> np.ndarray:
    q = p * np.asarray(multipliers, dtype=np.float32)
    return q / q.sum()


def predict_probs(bundle: Bundle, x: np.ndarray, *, tta: bool, calibrate: bool) -> np.ndarray:
    batch = tta_views(x) if tta else x
    out = np.asarray(bundle.model.predict_on_batch(batch), dtype=np.float32)
    p = out.mean(axis=0)
    if calibrate:
        p = apply_multipliers(p, bundle.multipliers)
    return p


def open_image(source) -> Image.Image:
    if isinstance(source, Image.Image):
        return source
    try:
        if isinstance(source, (bytes, bytearray)):
            source = io.BytesIO(source)
        img = Image.open(source)
        img.load()
        return img
    except Exception as err:
        raise ValueError("unreadable image") from err


def predict(
    source,
    *,
    tta: bool = True,
    calibrate: bool = True,
    bundle: Bundle | None = None,
    model_key: str | None = None,
) -> Prediction:
    bundle = bundle or load_bundle(model_key)
    start = time.perf_counter()
    x = bundle.preprocess.preprocess_image(open_image(source))
    p = predict_probs(bundle, x, tta=tta, calibrate=calibrate)
    idx = int(np.argmax(p))
    conf = float(p[idx])
    return Prediction(
        probs={name: float(v) for name, v in zip(bundle.class_names, p)},
        top1=bundle.class_names[idx],
        top1_index=idx,
        confidence=conf,
        status=status_for(conf),
        tta=tta,
        calibrated=calibrate,
        latency_s=time.perf_counter() - start,
        model_version=bundle.model_version,
        model_name=bundle.model_name,
    )
