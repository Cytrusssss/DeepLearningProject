import numpy as np
from PIL import Image, ImageOps

IMG_SIZE = (300, 300)


def preprocess_image(source, img_size=IMG_SIZE):
    img = source if isinstance(source, Image.Image) else Image.open(source)
    img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")
    img = img.resize((img_size[1], img_size[0]), resample=Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.float32)[None, ...]
