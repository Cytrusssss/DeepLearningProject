from __future__ import annotations

APP_TITLE = "Cassava Leaf Disease Demo"
APP_ICON = ":material/eco:"
TAGLINE = "Upload a cassava leaf photo and see what the trained model predicts, how confident it is, and why."

DISCLAIMER = (
    "Educational demo from a Deep Learning course project. It is **not a diagnostic tool**: the model can be "
    "confidently wrong. Confirm any suspected disease with a local agricultural extension officer or plant clinic."
)

STATUS = {
    "confident": (
        "Confident",
        ":material/check_circle:",
        "The model is fairly sure. It can still be wrong, so compare with the leaf in front of you.",
    ),
    "uncertain": (
        "Uncertain – double-check",
        ":material/help:",
        "The model is not sure. Check the other likely classes below and try a clearer photo.",
    ),
    "low": (
        "Low confidence – retake the photo",
        ":material/error:",
        "Treat this result as unreliable. Retake the photo in daylight with one leaf filling most of the frame.",
    ),
}

DIAGNOSE_TITLE = "Diagnose a cassava leaf"
EMPTY_STATE = "Choose a photo to begin: upload one, take one with your camera, or try a sample."
TAB_UPLOAD, TAB_CAMERA, TAB_SAMPLES = "Upload", "Camera", "Try a sample"
UPLOAD_LABEL = "Upload a leaf photo (JPG or PNG, up to 10 MB)"
CAMERA_LABEL = "Take a photo of a leaf"
CAMERA_HELP = "The camera needs HTTPS or localhost, and your browser's permission."
NO_SAMPLES = (
    "No sample images found. Put test images in `assets/samples/<class folder>/` "
    "(for example `assets/samples/Cassava___healthy/xyz.jpg`), then reload."
)
BTN_ANALYSE = "Analyse photo"
BTN_CLEAR = "Clear and start over"
BTN_DOWNLOAD_JSON = "Download result (JSON)"
BTN_DOWNLOAD_CAM = "Download figure (PNG)"
TOAST_SAMPLE = "Sample loaded"
SETTINGS_TITLE = "Advanced settings"
TTA_LABEL = "Test-time augmentation (TTA)"
TTA_HELP = (
    "Averages the model's answer over 4 flipped copies of the photo. Slower (about 4x the compute) and usually "
    "slightly more stable. Turn off for a faster answer."
)
CALIBRATE_LABEL = "Class calibration"
CALIBRATE_HELP = (
    "Rescales each class probability with per-class multipliers fitted on the validation set to balance "
    "errors between classes (it improves Macro-F1 a little)."
)
SETTINGS_CHANGED = "Settings changed: result updated."
PHOTO_TIPS_TITLE = "Tips for a good photo"
PHOTO_TIPS = (
    "- One leaf, in focus, filling most of the frame.\n"
    "- Daylight, without harsh shadows or a flash.\n"
    "- Keep fingers and other objects out of the picture (occlusion lowers accuracy).\n"
    "- Avoid heavily compressed or blurry images: the robustness tests show they hurt most."
)
SHOW_CAM = "Show where the model looked (Grad-CAM)"
CAM_HELP = (
    "Warm colours mark image regions that pushed the model toward the predicted class. The map is indicative, "
    "not proof: always check that it points at the leaf and not at the background."
)
CAM_CAPTION = "Original · Heatmap · Overlay. Warm = more influence on this prediction."
CAM_UNAVAILABLE = "The explanation view is not available for this model file."
GROUND_TRUTH_HIT = "Ground truth: **{label}**. The model got this one right."
GROUND_TRUTH_MISS = "Ground truth: **{label}**. The model got this one wrong, which is why the confidence matters."
CLOSE_CALL = "Close call: **{a}** ({pa:.0%}) and **{b}** ({pb:.0%}) are hard to tell apart for this photo."

QUALITY = {
    "small": "The image is small ({w}×{h}px). Use a larger photo (at least {min}px on the short side).",
    "dark": "The photo looks very dark. Take it in daylight.",
    "bright": "The photo looks overexposed. Avoid direct sun or flash.",
    "blurry": "The photo looks blurry. Hold the camera steady and tap to focus on the leaf.",
}

ERR_BAD_IMAGE = "This file could not be read as an image. Please upload a JPG or PNG photo."
ERR_TOO_BIG = "This file is larger than {mb} MB. Please use a smaller photo."
ERR_MODEL = "The model could not be loaded."
ERR_ARTIFACT_HINT = (
    "Copy the files exported by the notebook (`work/streamlit_artifacts/`) into the `artifacts/` folder, "
    "then reload this page."
)

TIP_MACRO_F1 = "Average F1 score over the 5 classes, each class counted equally. Better than accuracy when classes are imbalanced."
TIP_ACCURACY = "Share of test photos classified correctly."
TIP_ECE = "Expected Calibration Error: how far the model's confidence is from its real accuracy. Lower is better."
TIP_PARAMS = "Number of trainable weights in the network."

DISEASES = {
    "Bacterial Blight": {
        "summary": "Cassava bacterial blight is a bacterial disease (Xanthomonas) that spreads through infected cuttings and rain splash.",
        "symptoms": "Angular, water-soaked leaf spots that turn brown, leaf blight and wilting, and sometimes gum on stems.",
    },
    "Brown Streak Disease": {
        "summary": "Cassava brown streak disease is caused by viruses that spread through whiteflies and infected cuttings.",
        "symptoms": "Yellowing along the leaf veins, brown streaks on green stems, and a corky brown rot inside the roots that can be hidden above ground.",
    },
    "Green Mottle": {
        "summary": "A leaf pattern class in this dataset marked by pale green or yellow mottling.",
        "symptoms": "Pale green to yellow mottling or speckling, sometimes with smaller or distorted leaves. It can look like mosaic disease, which is the model's most common mix-up.",
    },
    "Healthy": {
        "summary": "No disease symptoms are visible on this leaf.",
        "symptoms": "Evenly green leaf without mottling, streaks, spots or distortion. A healthy-looking leaf does not rule out an early infection elsewhere on the plant.",
    },
    "Mosaic Disease": {
        "summary": "Cassava mosaic disease is caused by viruses that spread through whiteflies and infected cuttings.",
        "symptoms": "Yellow or pale green mosaic patches, leaf distortion or curling, reduced leaf size and stunted plants.",
    },
}
NEXT_STEPS = (
    "Check other leaves and the stem, compare with your local extension guidance, and ask a local agricultural "
    "extension officer or plant clinic to confirm. Use clean planting material."
)
NEXT_STEPS_HEALTHY = "Keep monitoring the plant. If you see new symptoms, take another photo and ask a local extension officer."

INSIGHTS_TITLE = "Model insights"
INSIGHTS_INTRO = "The evidence behind the model: how it was evaluated, how it compares with alternatives, and where it fails."
SRC_ARTIFACTS = "Source: files exported by the notebook."
SRC_BUILTIN = "Source: reference values copied from the notebook output (the exported file was not found)."
MISSING_REPORT = (
    "Per-class metrics and the confusion matrix need `artifacts/best_model_report.json`. "
    "Run the export cell described in PLAN.md section 4.1 in the notebook."
)
OVERVIEW_NOTE = (
    "This app can run model B (EfficientNet-B0) and model D (ConvNeXt-Tiny). "
    "The currently selected model is **{name}** with TTA and class calibration."
)
COMPARE_NOTE = (
    "Sequential transfer (A, via Plant Village) and direct transfer (B) show no meaningful difference over 3 seeds "
    "(Macro-F1 0.755 vs 0.759). Only seed 0 was exported for the models shown here."
)
ROBUST_NOTE = (
    "Each bar is the same test set with a synthetic field corruption. The biggest drops come from heavy JPEG "
    "compression, blur and covering the leaf centre. Plain predictions (no TTA, no calibration)."
)
CONF_NOTE = (
    "If the app only accepts predictions above a confidence threshold, accuracy on the accepted photos rises, "
    "but fewer photos get an answer. This trade-off sets the Confident / Uncertain / Low labels."
)
CONF_NOTE_REFERENCE = "The confidence table below is a built-in reference for {name}; export a per-model report to replace it."
DATA_NOTE = (
    "Mosaic Disease makes up 61.5% of the data (imbalance ratio 12.1x), which is why Macro-F1 and class weights were used."
)

ABOUT_TITLE = "About this project"
ABOUT_BODY = (
    "**Task.** Classify a cassava leaf photo into five classes: Bacterial Blight, Brown Streak Disease, Green Mottle, "
    "Healthy and Mosaic Disease.\n\n"
    "**Data.** 21,397 field photos (Kaggle *cassava-leaf-disease-classification*, v2), split 70 / 15 / 15 into "
    "14,977 / 3,210 / 3,210 images with a fixed seed. Duplicates across splits were removed.\n\n"
    "**Models.** The app supports EfficientNet-B0 (model B) and ConvNeXt-Tiny (model D), both fine-tuned in two stages "
    "at 300×300 pixels with class weights, label smoothing, Mixup/CutMix and early stopping on validation Macro-F1. "
    "At prediction time the app can average four flipped views (TTA) and apply per-class calibration multipliers fitted on the "
    "validation set.\n\n"
    "**How to read a result.** The percentage is the model's confidence, not a probability that the leaf truly has the "
    "disease. The model was measured on photos like those in the dataset; other crops, other cameras or heavy edits may behave worse."
)
LIMITATIONS = (
    "- **Only five classes, no reject class.** A photo of something that is not a cassava leaf still gets a disease label.\n"
    "- **Label noise.** Field annotations are imperfect and symptoms co-occur, so some \"errors\" are ambiguous.\n"
    "- **Similar-looking classes.** Green Mottle and Mosaic Disease are the most confused pair.\n"
    "- **Overconfidence.** Wrong answers can still have high confidence; the status label helps but does not remove this.\n"
    "- **Single seed.** The exported models are seed 0 only.\n"
    "- **Speed.** TTA runs the network four times; turn it off for a faster answer."
)
CREDITS = (
    "Dataset: Kaggle *cassava-leaf-disease-classification* (nirmalsankalana, v2). "
    "Built with Keras 3, TensorFlow and Streamlit."
)
