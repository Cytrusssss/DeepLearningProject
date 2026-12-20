from __future__ import annotations

import json

import pandas as pd

from . import config

BASE_NAMES = {
    "M0": "Random Forest baseline (colour + edge features)",
    "A": "EfficientNet-B0 via Plant Village (sequential transfer)",
    "B": "EfficientNet-B0 (direct transfer)",
    "C": "EfficientNet-B0, hard class weights (ablation)",
    "D": "ConvNeXt-Tiny (direct transfer)",
    "E": "ResNet50 (direct transfer)",
}
SUFFIX_NAMES = {"": "", "_TTA": " + TTA", "_TTA_CAL": " + TTA + multipliers"}

_COMPARISON = [
    ("M0", 0.2684, 0.6408, 0.2652, 0.0401, 1146584, 32.21),
    ("A", 0.7336, 0.8555, 0.7515, 0.0356, 4055976, 16.28),
    ("A_TTA", 0.7339, 0.8576, 0.7542, 0.0420, 4055976, 16.28),
    ("A_TTA_CAL", 0.7512, 0.8673, 0.7642, 0.0266, 4055976, 16.28),
    ("B", 0.7289, 0.8629, 0.7651, 0.0637, 4055976, 16.28),
    ("B_TTA", 0.7402, 0.8607, 0.7574, 0.0631, 4055976, 16.28),
    ("B_TTA_CAL", 0.7482, 0.8645, 0.7668, 0.0654, 4055976, 16.28),
    ("C", 0.7149, 0.8227, 0.7283, 0.0356, 4055976, 16.28),
    ("C_TTA", 0.7203, 0.8262, 0.7294, 0.0460, 4055976, 16.28),
    ("C_TTA_CAL", 0.7461, 0.8576, 0.7577, 0.0418, 4055976, 16.28),
    ("D", 0.7654, 0.8667, 0.7716, 0.0446, 27823973, 106.64),
    ("D_TTA", 0.7702, 0.8735, 0.7846, 0.0545, 27823973, 106.64),
    ("D_TTA_CAL", 0.7857, 0.8766, 0.7837, 0.0429, 27823973, 106.64),
    ("E", 0.7014, 0.8411, 0.7254, 0.0379, 23597969, 90.65),
    ("E_TTA", 0.7043, 0.8452, 0.7287, 0.0458, 23597969, 90.65),
    ("E_TTA_CAL", 0.7178, 0.8477, 0.7304, 0.0437, 23597969, 90.65),
]

_CONDITIONS = ["Clean (reference)", "Low light (0.65x)", "Harsh sun (1.35x)", "Defocus blur (5x5)", "Heavy JPEG (q=25)", "25% Center Occlusion"]
_ROBUSTNESS = {
    "B (EfficientNet-B0)": [(0.8632, 0.7653), (0.8383, 0.7416), (0.8246, 0.7226), (0.8271, 0.7070), (0.7988, 0.6597), (0.7988, 0.6735)],
    "D (ConvNeXt-Tiny)": [(0.8657, 0.7700), (0.8579, 0.7666), (0.8480, 0.7504), (0.8268, 0.7106), (0.8140, 0.6995), (0.8389, 0.7358)],
    "E (ResNet50)": [(0.8411, 0.7254), (0.8097, 0.6947), (0.8171, 0.6924), (0.7941, 0.6486), (0.6654, 0.5132), (0.7875, 0.6395)],
}

_ABSTENTION = {
    "D": [
        {"threshold": 0.0, "accepted_pct": 100.00, "accuracy_on_accepted": 0.8766},
        {"threshold": 0.5, "accepted_pct": 92.27, "accuracy_on_accepted": 0.9092},
        {"threshold": 0.6, "accepted_pct": 86.11, "accuracy_on_accepted": 0.9287},
        {"threshold": 0.7, "accepted_pct": 78.91, "accuracy_on_accepted": 0.9495},
        {"threshold": 0.8, "accepted_pct": 69.81, "accuracy_on_accepted": 0.9661},
        {"threshold": 0.9, "accepted_pct": 53.93, "accuracy_on_accepted": 0.9792},
    ],
}

_PAIRS_D = [
    ("Green Mottle", "Mosaic Disease", 44),
    ("Healthy", "Bacterial Blight", 38),
    ("Mosaic Disease", "Green Mottle", 37),
    ("Healthy", "Mosaic Disease", 33),
    ("Brown Streak Disease", "Healthy", 30),
    ("Bacterial Blight", "Healthy", 29),
    ("Healthy", "Green Mottle", 26),
    ("Healthy", "Brown Streak Disease", 24),
    ("Green Mottle", "Healthy", 22),
    ("Brown Streak Disease", "Bacterial Blight", 20),
]

_DISTRIBUTION = {
    "Mosaic Disease": (9210, 1974, 1974),
    "Healthy": (1804, 387, 386),
    "Green Mottle": (1670, 358, 358),
    "Brown Streak Disease": (1532, 328, 329),
    "Bacterial Blight": (761, 163, 163),
}


def variant_label(variant: str) -> str:
    for suffix in ("_TTA_CAL", "_TTA", ""):
        if variant.endswith(suffix):
            base = variant[: len(variant) - len(suffix)] if suffix else variant
            label = BASE_NAMES.get(base)
            if label:
                return label + SUFFIX_NAMES[suffix]
    return variant


def _read_csv(name: str) -> pd.DataFrame | None:
    path = config.ARTIFACTS_DIR / name
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def comparison(model_key: str | None = None) -> tuple[pd.DataFrame, bool]:
    raw = _read_csv("computational_cost.csv")
    cols = {
        "Variant": "Variant",
        "Val F1 (macro)": "Val Macro-F1",
        "Accuracy": "Accuracy",
        "F1 (macro)": "Macro-F1",
        "ECE": "ECE",
        "Total Params": "Params",
        "Model Size (MB)": "Size (MB)",
    }
    if raw is not None and set(cols).issubset(raw.columns):
        df = raw[list(cols)].rename(columns=cols)
        from_artifacts = True
    else:
        df = pd.DataFrame(
            _COMPARISON,
            columns=["Variant", "Val Macro-F1", "Accuracy", "Macro-F1", "ECE", "Params", "Size (MB)"],
        )
        from_artifacts = False
    df = df[~df["Variant"].str.endswith("_LA")].copy()
    df.insert(1, "Model", df["Variant"].map(variant_label))
    served_variant = config.model_variant(model_key or config.DEFAULT_MODEL_KEY)
    df["Served"] = df["Variant"] == served_variant
    return df.reset_index(drop=True), from_artifacts


def served_summary(model_key: str | None = None, comparison_df: pd.DataFrame | None = None) -> dict:
    df = comparison_df if comparison_df is not None else comparison(model_key)[0]
    served_variant = config.model_variant(model_key or config.DEFAULT_MODEL_KEY)
    row = df[df["Variant"] == served_variant]
    if row.empty:
        row = df.iloc[[0]]
    r = row.iloc[0]
    return {
        "accuracy": float(r["Accuracy"]),
        "macro_f1": float(r["Macro-F1"]),
        "ece": float(r["ECE"]),
        "params": int(r["Params"]),
        "size_mb": float(r["Size (MB)"]),
        "variant": str(r["Variant"]),
    }


def robustness() -> tuple[pd.DataFrame, bool]:
    raw = _read_csv("robustness_results.csv")
    if raw is not None and {"Model", "Condition", "Accuracy", "F1 (macro)"}.issubset(raw.columns):
        df = raw[["Model", "Condition", "Accuracy", "F1 (macro)"]].rename(columns={"F1 (macro)": "Macro-F1"})
        df["Model"] = df["Model"].str.replace("Direct transfer (B): EfficientNet-B0", "B (EfficientNet-B0)", regex=False)
        df["Model"] = df["Model"].str.replace("D: ConvNeXt-Tiny", "D (ConvNeXt-Tiny)", regex=False)
        df["Model"] = df["Model"].str.replace("E: ResNet50", "E (ResNet50)", regex=False)
        return df, True
    rows = [(m, c, a, f) for m, vals in _ROBUSTNESS.items() for c, (a, f) in zip(_CONDITIONS, vals)]
    return pd.DataFrame(rows, columns=["Model", "Condition", "Accuracy", "Macro-F1"]), False


def best_report() -> dict | None:
    path = config.ARTIFACTS_DIR / "best_model_report.json"
    try:
        return json.loads(path.read_text()) if path.exists() else None
    except Exception:
        return None


def abstention(model_key: str | None = None) -> tuple[pd.DataFrame, bool]:
    report = best_report()
    report_model = (report or {}).get("model_key")
    if report and report.get("abstention") and (model_key is None or report_model == model_key):
        return pd.DataFrame(report["abstention"]), True
    key = (model_key or config.DEFAULT_MODEL_KEY).upper()
    if key in _ABSTENTION:
        return pd.DataFrame(_ABSTENTION[key]), False
    return pd.DataFrame(_ABSTENTION["D"]), False


def confusion_pairs() -> tuple[pd.DataFrame, str]:
    raw = _read_csv("top_confusion_pairs.csv")
    if raw is not None and {"True Label", "Predicted Label", "Errors"}.issubset(raw.columns):
        return raw[["True Label", "Predicted Label", "Errors"]], "artifacts"
    return pd.DataFrame(_PAIRS_D, columns=["True Label", "Predicted Label", "Errors"]), "built-in reference (model D)"


def distribution() -> pd.DataFrame:
    rows = [(cls, split, n) for cls, counts in _DISTRIBUTION.items() for split, n in zip(("train", "val", "test"), counts)]
    return pd.DataFrame(rows, columns=["Class", "Split", "Images"])
