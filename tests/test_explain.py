import io

import numpy as np
from PIL import Image

from cassava_demo import explain
from conftest import needs_model

pytestmark = needs_model


def test_head_split_reproduces_model_output(bundle, leaf):
    x = bundle.preprocess.preprocess_image(leaf)
    full = np.asarray(bundle.model.predict_on_batch(x), dtype=np.float32)
    split = explain.head_logits_from_features(bundle, x)
    assert np.abs(full - split).max() < 1e-4


def test_cam_shape_and_range(bundle, leaf):
    x = bundle.preprocess.preprocess_image(leaf)
    for c in range(5):
        cam = explain.cam_heatmap(bundle, x, c)
        assert cam.shape == (300, 300) and 0.0 <= cam.min() and cam.max() <= 1.0


def test_zero_cam_does_not_crash():
    out = explain.overlay(np.zeros((8, 8, 3), np.uint8), np.zeros((8, 8), np.float32))
    assert out.shape == (8, 8, 3)


def test_figure_png_is_a_valid_image(bundle, leaf):
    png = explain.explain_image(bundle, leaf, 0, "Predicted: test")
    img = Image.open(io.BytesIO(png))
    assert img.size[0] > 900 and img.format == "PNG"
