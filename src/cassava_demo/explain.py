from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .model import Bundle

_ANCHORS = np.array(
    [
        [0.00, 0, 0, 4],
        [0.25, 87, 16, 110],
        [0.50, 188, 55, 84],
        [0.75, 249, 142, 9],
        [1.00, 252, 255, 164],
    ],
    dtype=np.float32,
)


def colorize(cam: np.ndarray) -> np.ndarray:
    cam = np.clip(cam, 0.0, 1.0)
    channels = [np.interp(cam, _ANCHORS[:, 0], _ANCHORS[:, c]) for c in (1, 2, 3)]
    return np.stack(channels, axis=-1).astype(np.uint8)


def cam_heatmap(bundle: Bundle, x: np.ndarray, class_index: int) -> np.ndarray:
    if bundle.feature_model is None:
        raise RuntimeError("feature model unavailable")
    feats = np.asarray(bundle.feature_model.predict_on_batch(x), dtype=np.float32)[0]
    cam = np.maximum(feats @ bundle.head_kernel[:, class_index], 0.0)
    peak = float(cam.max())
    cam = cam / peak if peak > 1e-8 else np.zeros_like(cam)
    h, w = x.shape[1:3]
    resized = Image.fromarray((cam * 255).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def head_logits_from_features(bundle: Bundle, x: np.ndarray) -> np.ndarray:
    feats = np.asarray(bundle.feature_model.predict_on_batch(x), dtype=np.float32)
    logits = feats.mean(axis=(1, 2)) @ bundle.head_kernel + bundle.head_bias
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def overlay(image_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heat = colorize(cam).astype(np.float32)
    return np.clip((1 - alpha) * image_rgb.astype(np.float32) + alpha * heat, 0, 255).astype(np.uint8)


def _font(size: int):
    for name in ("DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def figure_png(image_rgb: np.ndarray, cam: np.ndarray, title: str = "") -> bytes:
    h, w = image_rgb.shape[:2]
    panels = [("Original", image_rgb), ("Heatmap", colorize(cam)), ("Overlay", overlay(image_rgb, cam))]
    top = 54 if title else 30
    canvas = Image.new("RGB", (w * 3 + 4 * 8, h + top + 8), "white")
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.text((8, 6), title, fill="black", font=_font(16))
    for i, (name, arr) in enumerate(panels):
        x0 = 8 + i * (w + 8)
        draw.text((x0, top - 22), name, fill="black", font=_font(14))
        canvas.paste(Image.fromarray(arr), (x0, top))
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def explain_image(bundle: Bundle, source, class_index: int, title: str = "") -> bytes:
    from .inference import open_image

    x = bundle.preprocess.preprocess_image(open_image(source))
    cam = cam_heatmap(bundle, x, class_index)
    return figure_png(x[0].astype(np.uint8), cam, title)
