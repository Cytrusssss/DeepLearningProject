from __future__ import annotations

import importlib.util
import json
import os
import threading
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from types import ModuleType

from . import config

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
if config.DEVICE != "gpu":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import keras


@dataclass
class Bundle:
    model: "keras.Model"
    feature_model: "keras.Model | None"
    head_kernel: np.ndarray
    head_bias: np.ndarray
    class_folders: tuple[str, ...]
    class_names: tuple[str, ...]
    multipliers: np.ndarray
    preprocess: ModuleType
    model_key: str
    model_name: str
    model_version: str


_DOWNLOAD_LOCK = threading.Lock()


def _require(path):
    if not path.exists():
        raise config.ArtifactError(f"Missing file: {path.name} (expected in {path.parent}).")
    return path


def _ensure_model_file(model_cfg: dict):
    path = config.ARTIFACTS_DIR / model_cfg["model_file"]
    if path.exists():
        return path
    url = model_cfg.get("model_url")
    if not url:
        raise config.ArtifactError(f"Missing file: {path.name} (expected in {path.parent}).")
    with _DOWNLOAD_LOCK:
        if path.exists():
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        try:
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(path)
        except Exception as err:
            tmp.unlink(missing_ok=True)
            raise config.ArtifactError(f"Could not download {path.name}: {err}") from err
        return path


def _load_preprocess() -> ModuleType:
    path = _require(config.ARTIFACTS_DIR / "preprocess.py")
    spec = importlib.util.spec_from_file_location("cassava_preprocess", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if tuple(module.IMG_SIZE) != config.IMG_SIZE:
        raise config.ArtifactError(f"preprocess.py uses IMG_SIZE={module.IMG_SIZE}, expected {config.IMG_SIZE}.")
    return module


def _load_class_folders() -> tuple[str, ...]:
    data = json.loads(_require(config.ARTIFACTS_DIR / "class_names.json").read_text())
    names = tuple(data["cassava"])
    if names != config.CLASS_FOLDERS:
        raise config.ArtifactError(
            f"class_names.json order {names} does not match the expected order {config.CLASS_FOLDERS}."
        )
    return names


def _load_multipliers(model_key: str) -> np.ndarray:
    data = json.loads(_require(config.ARTIFACTS_DIR / "class_multipliers.json").read_text())
    key = f"{model_key}_seed0"
    try:
        mult = np.asarray(data["multipliers"][key], dtype=np.float32)
    except KeyError as err:
        raise config.ArtifactError(f"class_multipliers.json has no entry '{key}'.") from err
    if mult.shape != (config.NUM_CLASSES,) or not np.all(mult > 0):
        raise config.ArtifactError(f"Multipliers '{key}' must be {config.NUM_CLASSES} positive numbers.")
    return mult


@lru_cache(maxsize=1)
def _load_bundle_cached(key: str) -> Bundle:
    model_cfg = config.get_model_config(key)
    folders = _load_class_folders()
    multipliers = _load_multipliers(model_cfg["key"])
    preprocess = _load_preprocess()
    model_path = _ensure_model_file(model_cfg)

    try:
        model = keras.models.load_model(model_path, compile=False)
    except Exception as err:
        raise config.ArtifactError(f"Could not load {model_path.name}: {err}") from err

    in_shape = tuple(model.input_shape[1:])
    if in_shape != (*config.IMG_SIZE, 3) or model.output_shape[-1] != config.NUM_CLASSES:
        raise config.ArtifactError(f"Unexpected model shapes: input {in_shape}, output {model.output_shape}.")

    head = model.get_layer(model_cfg["head_layer"])
    kernel, bias = (np.asarray(w, dtype=np.float32) for w in head.get_weights())

    try:
        backbone = model.get_layer(model_cfg["backbone_layer"])
        feature_model = keras.Model(model.input, backbone(model.input))
    except Exception:
        feature_model = None

    for n in (1, 4):
        model.predict_on_batch(np.zeros((n, *config.IMG_SIZE, 3), dtype=np.float32))
    if feature_model is not None:
        feature_model.predict_on_batch(np.zeros((1, *config.IMG_SIZE, 3), dtype=np.float32))

    return Bundle(
        model=model,
        feature_model=feature_model,
        head_kernel=kernel,
        head_bias=bias,
        class_folders=folders,
        class_names=tuple(config.DISPLAY_NAMES[f] for f in folders),
        multipliers=multipliers,
        preprocess=preprocess,
        model_key=model_cfg["key"],
        model_name=model_cfg["display_name"],
        model_version=model_cfg["model_version"],
    )


def load_bundle(model_key: str | None = None) -> Bundle:
    return _load_bundle_cached(config.get_model_config(model_key)["key"])


def available_model_keys() -> list[str]:
    keys = []
    for key, cfg in config.MODELS.items():
        if (config.ARTIFACTS_DIR / cfg["model_file"]).exists() or cfg.get("model_url"):
            keys.append(key)
    return keys
