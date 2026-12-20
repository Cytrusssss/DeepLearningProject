from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from cassava_demo import config, explain  # noqa: E402
from cassava_demo.explain import _font  # noqa: E402
from cassava_demo.inference import predict  # noqa: E402
from cassava_demo.model import load_bundle  # noqa: E402
from cassava_demo.samples import list_samples  # noqa: E402


def tile(bundle, sample, tta: bool, calibrate: bool, model_key: str):
    pred = predict(sample.path.read_bytes(), tta=tta, calibrate=calibrate, bundle=bundle, model_key=model_key)
    x = bundle.preprocess.preprocess_image(Image.open(sample.path))
    cam = explain.cam_heatmap(bundle, x, pred.top1_index)
    image = x[0].astype(np.uint8)
    img = Image.fromarray(explain.overlay(image, cam))
    canvas = Image.new("RGB", (img.width, img.height + 46), "white")
    canvas.paste(img, (0, 0))
    draw = ImageDraw.Draw(canvas)
    ok = pred.top1 == sample.label
    draw.text((4, img.height + 3), f"True: {sample.label}", fill="black", font=_font(12))
    draw.text((4, img.height + 24), f"Pred: {pred.top1} ({pred.confidence:.0%})", fill=(20, 120, 40) if ok else (180, 30, 30), font=_font(12))
    return pred, ok, canvas, Image.fromarray(image)


def grid(tiles: list[Image.Image], title: str) -> Image.Image:
    w, h = tiles[0].size
    canvas = Image.new("RGB", (len(tiles) * (w + 6) + 6, h + 40), "white")
    ImageDraw.Draw(canvas).text((6, 8), title, fill="black", font=_font(18))
    for i, t in enumerate(tiles):
        canvas.paste(t, (6 + i * (w + 6), 34))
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

    summary_rows = []
    for folder in config.CLASS_FOLDERS:
        correct, wrong, first_pair = [], [], None
        for s in (s for s in samples if s.folder == folder):
            pred, ok, t, orig = tile(bundle, s, not args.no_tta, not args.no_calibration, args.model)
            first_pair = first_pair or (orig, t)
            bucket = correct if ok else wrong
            if len(bucket) < args.per_class:
                bucket.append(t)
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
        for r, (orig, t) in enumerate(summary_rows):
            sheet.paste(orig.resize((w, w)), (6, 6 + r * (h + 6)))
            sheet.paste(t, (12 + w, 6 + r * (h + 6)))
        sheet.save(args.out / "gradcam_summary.png")
        print(f"Saved {args.out / 'gradcam_summary.png'}")


if __name__ == "__main__":
    main()
