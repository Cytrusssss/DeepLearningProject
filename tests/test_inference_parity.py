import numpy as np
import pytest

from cassava_demo import config
from cassava_demo.inference import predict, predict_probs, tta_views
from cassava_demo.samples import list_samples
from conftest import MODEL_KEYS, needs_model, to_bytes

pytestmark = needs_model


def test_bundle_is_consistent(bundle):
    assert bundle.class_folders == config.CLASS_FOLDERS
    assert bundle.multipliers.shape == (5,) and (bundle.multipliers > 0).all()
    assert bundle.model.input_shape == (None, 300, 300, 3)
    assert bundle.feature_model is not None


def test_plain_prediction_equals_direct_model_call(bundle, leaf):
    x = bundle.preprocess.preprocess_image(leaf)
    direct = np.asarray(bundle.model.predict_on_batch(x), dtype=np.float32)[0]
    pred = predict(leaf, tta=False, calibrate=False, bundle=bundle)
    assert np.abs(np.array(list(pred.probs.values())) - direct).max() < 1e-5


def test_probabilities_are_valid_for_every_option_combination(bundle, leaf):
    for tta in (False, True):
        for cal in (False, True):
            pred = predict(to_bytes(leaf), tta=tta, calibrate=cal, bundle=bundle)
            assert sum(pred.probs.values()) == pytest.approx(1.0, abs=1e-4)
            assert pred.top1 == max(pred.probs, key=pred.probs.get)
            assert pred.confidence == pytest.approx(pred.probs[pred.top1])


def test_batched_tta_matches_four_separate_calls(bundle, leaf):
    x = bundle.preprocess.preprocess_image(leaf)
    separate = np.mean([np.asarray(bundle.model.predict_on_batch(v[None]), dtype=np.float32)[0] for v in tta_views(x)], axis=0)
    batched = predict_probs(bundle, x, tta=True, calibrate=False)
    assert np.abs(separate - batched).max() < 1e-4


def test_samples_are_mostly_classified_correctly(bundle):
    items = list_samples(per_class=2)
    if not items:
        pytest.skip("no sample images in assets/samples")
    hits = sum(predict(s.path.read_bytes(), bundle=bundle).top1 == s.label for s in items)
    assert hits >= 0.7 * len(items), f"only {hits}/{len(items)} correct: check preprocessing before blaming the model"


@pytest.mark.skipif("D" not in MODEL_KEYS, reason="model D not in artifacts/")
def test_model_d_bundle_loads_and_predicts(leaf):
    from cassava_demo.model import load_bundle

    b = load_bundle("D")
    pred = predict(leaf, tta=True, calibrate=True, bundle=b)
    assert b.model_key == "D"
    assert pred.model_name == "ConvNeXt-Tiny"
    assert sum(pred.probs.values()) == pytest.approx(1.0, abs=1e-4)
