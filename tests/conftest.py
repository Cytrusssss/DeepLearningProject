import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cassava_demo import config  # noqa: E402

MODEL_KEYS = [k for k, v in config.MODELS.items() if (config.ARTIFACTS_DIR / v["model_file"]).exists()]
DEFAULT_TEST_MODEL = "B" if "B" in MODEL_KEYS else (MODEL_KEYS[0] if MODEL_KEYS else config.DEFAULT_MODEL_KEY)
MODEL_PRESENT = (config.ARTIFACTS_DIR / config.SERVED["model_file"]).exists()
needs_model = pytest.mark.skipif(not MODEL_PRESENT, reason="model file not in artifacts/")


def make_image(size=(640, 480), seed=0) -> Image.Image:
    rng = np.random.default_rng(seed)
    h, w = size[1], size[0]
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[..., 1] = np.linspace(80, 180, w)[None, :]
    base[..., 0] = 60 + 30 * np.sin(np.linspace(0, 6, h))[:, None]
    base += rng.normal(0, 18, base.shape)
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))


def to_bytes(img: Image.Image, fmt="JPEG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture(scope="session")
def leaf():
    return make_image()


@pytest.fixture(scope="session")
def bundle():
    if not MODEL_PRESENT:
        pytest.skip("model file not in artifacts/")
    from cassava_demo.model import load_bundle

    return load_bundle(DEFAULT_TEST_MODEL)
