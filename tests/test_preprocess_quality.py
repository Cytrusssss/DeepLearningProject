import numpy as np
from PIL import Image

from cassava_demo import config, quality
from conftest import make_image, to_bytes


def _pre():
    import importlib.util

    spec = importlib.util.spec_from_file_location("pre", config.ARTIFACTS_DIR / "preprocess.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_preprocess_shape_dtype_range(leaf):
    x = _pre().preprocess_image(leaf)
    assert x.shape == (1, 300, 300, 3) and x.dtype == np.float32
    assert 0 <= x.min() and x.max() <= 255 and x.max() > 1


def test_preprocess_handles_rgba_and_grayscale(leaf):
    pre = _pre()
    assert pre.preprocess_image(leaf.convert("RGBA")).shape == (1, 300, 300, 3)
    assert pre.preprocess_image(leaf.convert("L")).shape == (1, 300, 300, 3)


def test_quality_flags_small_dark_blurry():
    assert any("small" in h.lower() for h in quality.assess(Image.new("RGB", (100, 80), (90, 140, 70))))
    assert any("dark" in h.lower() for h in quality.assess(Image.new("RGB", (400, 400), (5, 5, 5))))
    assert any("blurry" in h.lower() for h in quality.assess(Image.new("RGB", (400, 400), (90, 140, 70))))


def test_quality_clean_textured_image_has_no_hints():
    assert quality.assess(make_image((600, 450))) == []
    assert isinstance(to_bytes(make_image()), bytes)
