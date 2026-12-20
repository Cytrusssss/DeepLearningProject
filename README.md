# Cassava Leaf Disease Demo

Streamlit demo for cassava leaf disease classification (5 classes) with confidence labels, Grad-CAM, and model insights.

## Setup (Python 3.13)

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

## Artifacts

Place the notebook exports in `artifacts/`:

| File | Purpose |
|---|---|
| `cassava_model_B.keras` | EfficientNet-B0 model (default) |
| `cassava_model_D_convnext.keras` | ConvNeXt-Tiny model (optional, enables model switch) |
| `class_names.json`, `class_multipliers.json`, `preprocess.py` | Required inference metadata |
| `computational_cost.csv`, `robustness_results.csv`, `top_confusion_pairs.csv` | Insights page data (fallback values exist) |
| `best_model_report.json` | Per-class/confusion/abstention report (optional) |

Sample photos (optional): put test images in `assets/samples/<class folder>/`.

## Run

```bash
streamlit run app.py
```

Use the model selector on the Diagnose page to switch between available models (B/D).

Optional environment variables:
- `CASSAVA_DEVICE=gpu` to use GPU (default: CPU)
- `CASSAVA_ARTIFACTS=/path/to/artifacts`
- `CASSAVA_SAMPLES=/path/to/samples`

## Test

```bash
pytest -q
```

## Grad-CAM figures

```bash
python scripts/make_gradcam_figures.py --images-dir assets/samples --per-class 3 --out report_figures --model B
```
