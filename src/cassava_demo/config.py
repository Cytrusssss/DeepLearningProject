from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = Path(os.environ.get("CASSAVA_ARTIFACTS", ROOT / "artifacts"))
SAMPLES_DIR = Path(os.environ.get("CASSAVA_SAMPLES", ROOT / "assets" / "samples"))
REPORT_FIGURES_DIR = ROOT / "report_figures"

MODELS = {
    "B": {
        "key": "B",
        "model_file": "cassava_model_B.keras",
        "model_url": "https://huggingface.co/1loral1/casava-leaf-disease/resolve/main/cassava_model_B.keras?download=true",
        "backbone_layer": "efficientnetb0",
        "head_layer": "classifier_head",
        "model_version": "B_TTA_CAL_seed0",
        "display_name": "EfficientNet-B0",
        "short_name": "Model B (EfficientNet-B0)",
    },
    "D": {
        "key": "D",
        "model_file": "cassava_model_D_convnext.keras",
        "model_url": "https://huggingface.co/1loral1/casava-leaf-disease/resolve/main/cassava_model_D_convnext.keras?download=true",
        "backbone_layer": "convnext_tiny",
        "head_layer": "classifier_head",
        "model_version": "D_TTA_CAL_seed0",
        "display_name": "ConvNeXt-Tiny",
        "short_name": "Model D (ConvNeXt-Tiny)",
    },
}
DEFAULT_MODEL_KEY = "B"


def get_model_config(model_key: str | None = None) -> dict:
    key = (model_key or DEFAULT_MODEL_KEY).upper()
    if key not in MODELS:
        raise KeyError(f"Unknown model key: {key}")
    return MODELS[key]


def model_variant(model_key: str | None = None) -> str:
    return f"{get_model_config(model_key)['key']}_TTA_CAL"


SERVED = get_model_config(DEFAULT_MODEL_KEY)
SERVED_VARIANT = model_variant(DEFAULT_MODEL_KEY)

CLASS_FOLDERS = (
    "Cassava___bacterial_blight",
    "Cassava___brown_streak_disease",
    "Cassava___green_mottle",
    "Cassava___healthy",
    "Cassava___mosaic_disease",
)
DISPLAY_NAMES = {
    "Cassava___bacterial_blight": "Bacterial Blight",
    "Cassava___brown_streak_disease": "Brown Streak Disease",
    "Cassava___green_mottle": "Green Mottle",
    "Cassava___healthy": "Healthy",
    "Cassava___mosaic_disease": "Mosaic Disease",
}
NUM_CLASSES = len(CLASS_FOLDERS)
IMG_SIZE = (300, 300)

THRESH_CONFIDENT = 0.80
THRESH_UNCERTAIN = 0.50

MAX_UPLOAD_MB = 10
ALLOWED_TYPES = ["jpg", "jpeg", "png"]
MIN_SHORT_SIDE_PX = 150

DEVICE = os.environ.get("CASSAVA_DEVICE", "cpu").lower()


class ArtifactError(RuntimeError):
    pass
