"""
Synthetic corruptions of the GTSRB test set, in the spirit of ImageNet-C
(Hendrycks & Dietterich, 2019), at 5 severities each.

Each image is first resized to 32x32 so a severity level means the same thing
for every image regardless of its original size. Random parts are seeded by
(corruption, severity, image index), so every run sees identical images.
"""

import io
import zlib

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from common import IMG_SIZE


def _rng(name, severity, idx):
    return np.random.default_rng(zlib.crc32(f"{name}-{severity}-{idx}".encode()))


def _arr(img):
    return np.asarray(img, dtype=np.float32) / 255.0


def _img(a):
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))


def gaussian_noise(img, s, rng):
    a = _arr(img)
    return _img(a + rng.normal(0, [0.04, 0.08, 0.12, 0.18, 0.26][s - 1], a.shape))


def gaussian_blur(img, s, rng):
    return img.filter(ImageFilter.GaussianBlur([0.5, 0.75, 1.0, 1.5, 2.0][s - 1]))


def motion_blur(img, s, rng):
    k = [3, 5, 7, 9, 11][s - 1]
    angle = rng.uniform(-45, 45)
    a = _arr(img)
    out = np.zeros_like(a)
    for t in np.linspace(-(k // 2), k // 2, k):
        dx, dy = t * np.cos(np.radians(angle)), t * np.sin(np.radians(angle))
        out += np.roll(np.roll(a, int(round(dy)), axis=0), int(round(dx)), axis=1)
    return _img(out / k)


def darkness(img, s, rng):
    return ImageEnhance.Brightness(img).enhance([0.6, 0.45, 0.3, 0.2, 0.12][s - 1])


def overexposure(img, s, rng):
    return ImageEnhance.Brightness(img).enhance([1.4, 1.7, 2.0, 2.4, 2.8][s - 1])


def low_contrast(img, s, rng):
    return ImageEnhance.Contrast(img).enhance([0.6, 0.45, 0.3, 0.2, 0.12][s - 1])


def fog(img, s, rng):
    alpha = [0.2, 0.3, 0.4, 0.5, 0.6][s - 1]
    coarse = rng.uniform(0.6, 1.0, (4, 4)).astype(np.float32)
    haze = np.asarray(Image.fromarray(coarse).resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC))
    a = _arr(img)
    return _img(a * (1 - alpha) + haze[..., None] * alpha)


def jpeg(img, s, rng):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=[30, 20, 12, 8, 5][s - 1])
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def pixelate(img, s, rng):
    side = max(4, int(IMG_SIZE * [0.8, 0.65, 0.5, 0.4, 0.3][s - 1]))
    return img.resize((side, side), Image.BOX).resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)


def occlusion(img, s, rng):
    """Grey patch covering a share of the sign (stickers, snow, vandalism)."""
    area = [0.05, 0.10, 0.15, 0.22, 0.30][s - 1]
    a = _arr(img).copy()
    side = int(round(np.sqrt(area) * IMG_SIZE))
    y, x = rng.integers(0, IMG_SIZE - side + 1, 2)
    a[y:y + side, x:x + side] = 0.5
    return _img(a)


def rotation(img, s, rng):
    deg = [10, 20, 30, 40, 50][s - 1] * rng.choice([-1, 1])
    return img.rotate(deg, resample=Image.BILINEAR, fillcolor=(128, 128, 128))


CORRUPTIONS = {f.__name__: f for f in [
    gaussian_noise, gaussian_blur, motion_blur, darkness, overexposure,
    low_contrast, fog, jpeg, pixelate, occlusion, rotation,
]}
SEVERITIES = [1, 2, 3, 4, 5]


def make_corrupter(name, severity):
    fn = CORRUPTIONS[name]

    def apply(img, idx):
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        return fn(img, severity, _rng(name, severity, idx)).convert("RGB")

    return apply


def split_name(name, severity):
    return f"test_{name}_{severity}"


def all_corrupted_splits():
    return [split_name(c, s) for c in CORRUPTIONS for s in SEVERITIES]


if __name__ == "__main__":
    # Write a preview grid: one test image under every corruption/severity.
    import sys
    import common
    from pathlib import Path

    idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    path, label = common.load_split("test")[idx]
    src = Image.open(path).convert("RGB")
    scale = 3
    grid = Image.new("RGB", (IMG_SIZE * scale * 6, IMG_SIZE * scale * len(CORRUPTIONS)), "white")
    for r, name in enumerate(CORRUPTIONS):
        tiles = [src.resize((IMG_SIZE, IMG_SIZE))] + [make_corrupter(name, s)(src, idx) for s in SEVERITIES]
        for c, t in enumerate(tiles):
            grid.paste(t.resize((IMG_SIZE * scale,) * 2, Image.NEAREST), (c * IMG_SIZE * scale, r * IMG_SIZE * scale))
    out = Path(common.FIG_DIR) / "corruption_preview.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out)
    print(f"rows: {list(CORRUPTIONS)} | columns: clean, severity 1-5 | {out}")
