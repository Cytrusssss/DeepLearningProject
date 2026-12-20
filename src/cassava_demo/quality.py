from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

from . import config, content

DARK_MEAN = 50.0
BRIGHT_MEAN = 215.0
BLUR_VARIANCE = 25.0


def laplacian_variance(gray: np.ndarray) -> float:
    g = gray.astype(np.float32)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def assess(img: Image.Image) -> list[str]:
    img = ImageOps.exif_transpose(img)
    hints: list[str] = []
    w, h = img.size
    if min(w, h) < config.MIN_SHORT_SIDE_PX:
        hints.append(content.QUALITY["small"].format(w=w, h=h, min=config.MIN_SHORT_SIDE_PX))

    thumb = img.convert("L")
    thumb.thumbnail((256, 256))
    gray = np.asarray(thumb)
    mean = float(gray.mean())
    if mean < DARK_MEAN:
        hints.append(content.QUALITY["dark"])
    elif mean > BRIGHT_MEAN:
        hints.append(content.QUALITY["bright"])
    if min(gray.shape) >= 8 and laplacian_variance(gray) < BLUR_VARIANCE:
        hints.append(content.QUALITY["blurry"])
    return hints
