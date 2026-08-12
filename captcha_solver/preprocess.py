"""Clean a captcha image before OCR.

The captchas we target look like: dark, distorted characters printed over thin
*colored* (light-blue / cyan) scratch lines on a light background. The colored
noise is the key weakness we exploit -- the text is near-grayscale and dark,
while the noise is bright and saturated, so we can wipe most of it out with a
saturation + brightness filter, then binarize what's left.

The main entry point is `preprocess()`, which returns a clean uint8 grayscale
image (dark text on a white background) ready to hand to the recognizer.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def _to_bgr(image) -> np.ndarray:
    """Accept a path, PIL image, or numpy array and return a BGR uint8 array."""
    if isinstance(image, (str, bytes)) or hasattr(image, "__fspath__"):
        arr = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if arr is None:
            raise ValueError(f"Could not read image: {image!r}")
        return arr
    if isinstance(image, Image.Image):
        arr = np.array(image.convert("RGB"))
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    arr = np.asarray(image)
    if arr.ndim == 2:  # grayscale
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 4:  # RGBA
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    if arr.ndim == 3 and arr.shape[2] == 3:
        # Assume RGB (PIL/np convention) and convert to BGR for OpenCV.
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    raise ValueError(f"Unsupported image shape: {arr.shape}")


def remove_colored_noise(bgr: np.ndarray, sat_thresh: int = 45, val_thresh: int = 60) -> np.ndarray:
    """Whiten out saturated, non-dark pixels (the colored scratch lines).

    A pixel is treated as noise when it is colorful (saturation above
    ``sat_thresh``) and not part of the dark text (value above ``val_thresh``).
    Those pixels are set to white so they vanish during thresholding.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    noise_mask = (sat > sat_thresh) & (val > val_thresh)
    out = bgr.copy()
    out[noise_mask] = (255, 255, 255)
    return out


def preprocess(
    image,
    upscale: int = 2,
    sat_thresh: int = 45,
    val_thresh: int = 60,
    remove_color: bool = True,
    min_blob_area: int = 8,
    close_kernel: int = 2,
) -> np.ndarray:
    """Return a clean grayscale image (dark text on white) ready for OCR.

    Parameters
    ----------
    image        : path, PIL image, or numpy array.
    upscale      : integer scale factor; small captchas OCR better enlarged.
    sat_thresh   : saturation above this = colored noise (see remove_colored_noise).
    val_thresh   : brightness above this required to count as noise (protects dark text).
    remove_color : set False to skip the colored-noise filter (for grayscale captchas).
    min_blob_area: connected components smaller than this many pixels are dropped as speckle.
    close_kernel : morphological-close kernel size to reconnect broken strokes (0 disables).
    """
    bgr = _to_bgr(image)

    if upscale and upscale > 1:
        bgr = cv2.resize(bgr, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)

    if remove_color:
        bgr = remove_colored_noise(bgr, sat_thresh=sat_thresh, val_thresh=val_thresh)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Otsu binarization. Text is the darkest thing left, so it drops to 0 (black)
    # while the light background/leftover noise goes to 255 (white).
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Kill tiny leftover speckles by removing small connected components.
    # Work on the "ink" (text = 255) by inverting first.
    ink = cv2.bitwise_not(binary)
    if min_blob_area and min_blob_area > 0:
        num, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        keep = np.zeros_like(ink)
        for i in range(1, num):  # 0 is background
            if stats[i, cv2.CC_STAT_AREA] >= min_blob_area:
                keep[labels == i] = 255
        ink = keep

    # Reconnect strokes broken by noise removal.
    if close_kernel and close_kernel > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel, close_kernel))
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k)

    # A light median blur smooths jagged edges without eating thin strokes.
    ink = cv2.medianBlur(ink, 3)

    clean = cv2.bitwise_not(ink)  # back to dark text on white
    return clean


def save_debug(clean: np.ndarray, path: str) -> None:
    """Write the cleaned image to disk so you can eyeball the preprocessing."""
    cv2.imwrite(str(path), clean)
