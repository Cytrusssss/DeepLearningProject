from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from PIL import Image, ImageDraw

from cassava_demo import config, explain
from cassava_demo.explain import _font
from cassava_demo.inference import predict_probs
from cassava_demo.model import load_bundle
from cassava_demo.samples import list_samples


def render_tile(bundle, image: Image.Image, label: str, tta: bool, calibrate: bool):
    x = bundle.preprocess.preprocess_image(image)
    probs = predict_probs(bundle, x, tta=tta, calibrate=calibrate)
    pred_index = int(np.argmax(probs))
    pred_label = bundle.class_names[pred_index]
    confidence = float(probs[pred_index])

    cam = explain.cam_heatmap(bundle, x, pred_index)
    rgb = x[0].astype(np.uint8)
    overlay = Image.fromarray(explain.overlay(rgb, cam))
    canvas = Image.new("RGB", (overlay.width, overlay.height + 46), "white")
    canvas.paste(overlay, (0, 0))
    draw = ImageDraw.Draw(canvas)
    ok = pred_label == label
    draw.text((4, overlay.height + 3), f"True: {label}", fill="black", font=_font(12))
    color = (20, 120, 40) if ok else (180, 30, 30)
    draw.text((4, overlay.height + 24), f"Pred: {pred_label} ({confidence:.0%})", fill=color, font=_font(12))
    return ok, canvas, Image.fromarray(rgb)


def grid(tiles: list[Image.Image], title: str) -> Image.Image:
    w, h = tiles[0].size
    canvas = Image.new("RGB", (len(tiles) * (w + 6) + 6, h + 40), "white")
    ImageDraw.Draw(canvas).text((6, 8), title, fill="black", font=_font(18))
    for i, tile_img in enumerate(tiles):
        canvas.paste(tile_img, (6 + i * (w + 6), 34))
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", type=Path, default=config.SAMPLES_DIR)
    ap.add_argument("--out", type=Path, default=config.REPORT_FIGURES_DIR)
    ap.add_argument("--per-class", type=int, default=3)
    ap.add_argument("--model", default=config.DEFAULT_MODEL_KEY, choices=sorted(config.MODELS))
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--no-calibration", action="store_true")
    args = ap.parse_args()

    bundle = load_bundle(args.model)
    samples = list_samples(args.images_dir)
    if not samples:
        sys.exit(f"No images found in {args.images_dir}/<class folder>/")
    args.out.mkdir(parents=True, exist_ok=True)

    by_folder = {folder: [] for folder in config.CLASS_FOLDERS}
    for sample in samples:
        by_folder.setdefault(sample.folder, []).append(sample)

    summary_rows = []
    for folder in config.CLASS_FOLDERS:
        correct, wrong, first_pair = [], [], None
        for sample in by_folder.get(folder, []):
            ok, tile_img, original = render_tile(
                bundle, Image.open(sample.path), sample.label, not args.no_tta, not args.no_calibration
            )
            first_pair = first_pair or (original, tile_img)
            bucket = correct if ok else wrong
            if len(bucket) < args.per_class:
                bucket.append(tile_img)
        tiles = correct + wrong
        if not tiles:
            continue
        name = config.DISPLAY_NAMES[folder]
        grid(tiles, f"{name}: {len(correct)} correct, {len(wrong)} wrong").save(args.out / f"gradcam_{folder}.png")
        summary_rows.append(first_pair)
        print(f"{name}: saved {len(tiles)} tiles")

    if summary_rows:
        w, h = summary_rows[0][1].size
        sheet = Image.new("RGB", (2 * (w + 6) + 6, len(summary_rows) * (h + 6) + 6), "white")
        for row, (original, tile_img) in enumerate(summary_rows):
            sheet.paste(original.resize((w, w)), (6, 6 + row * (h + 6)))
            sheet.paste(tile_img, (12 + w, 6 + row * (h + 6)))
        sheet.save(args.out / "gradcam_summary.png")
        print(f"Saved {args.out / 'gradcam_summary.png'}")


if __name__ == "__main__":
    main()
