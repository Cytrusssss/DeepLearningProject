import numpy as np
import pytest

from cassava_demo import config, content
from cassava_demo.inference import apply_multipliers, status_for, tta_views


def test_status_thresholds_at_boundaries():
    assert status_for(0.4999) == "low"
    assert status_for(0.5) == "uncertain"
    assert status_for(0.7999) == "uncertain"
    assert status_for(0.8) == "confident"


def test_tta_views_are_the_four_flips():
    x = np.arange(1 * 4 * 6 * 3, dtype=np.float32).reshape(1, 4, 6, 3)
    v = tta_views(x)
    assert v.shape == (4, 4, 6, 3)
    np.testing.assert_array_equal(v[0], x[0])
    np.testing.assert_array_equal(v[1], np.flip(x[0], axis=1))
    np.testing.assert_array_equal(v[2], np.flip(x[0], axis=0))
    np.testing.assert_array_equal(v[3], np.flip(x[0], axis=(0, 1)))


def test_multipliers_renormalise_and_can_change_argmax():
    p = np.array([0.4, 0.35, 0.1, 0.1, 0.05], dtype=np.float32)
    q = apply_multipliers(p, np.array([1, 2, 1, 1, 1], dtype=np.float32))
    assert q.sum() == pytest.approx(1.0, abs=1e-6) and q.argmax() == 1


def test_every_class_has_complete_content():
    assert set(content.DISEASES) == set(config.DISPLAY_NAMES.values())
    for info in content.DISEASES.values():
        assert info["summary"] and info["symptoms"]
    assert set(content.STATUS) == {"confident", "uncertain", "low"}
