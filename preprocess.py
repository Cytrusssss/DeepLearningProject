"""Preprocessing shared by the notebook and the Cassava Streamlit app.

It must match the training pipeline: RGB, 300x300 with antialiasing, float32 in the 0-255 range.
Do NOT divide by 255: the exported models contain their own preprocessing.
"""
import numpy as np
from PIL import Image, ImageOps

IMG_SIZE = (300, 300)  # (height, width)


def preprocess_image(source, img_size=IMG_SIZE):
    """Path, file-like object (e.g. a Streamlit UploadedFile) or PIL image -> float32 array of shape (1, H, W, 3), 0-255."""
    img = source if isinstance(source, Image.Image) else Image.open(source)
    img = ImageOps.exif_transpose(img)  # respect the camera orientation
    img = img.convert("RGB")
    img = img.resize((img_size[1], img_size[0]), resample=Image.Resampling.BILINEAR)  # PIL antialiases when downscaling
    return np.asarray(img, dtype=np.float32)[None, ...]
