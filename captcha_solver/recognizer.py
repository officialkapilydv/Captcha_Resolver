"""Pretrained OCR recognizer (EasyOCR) tuned for single-line captchas.

EasyOCR downloads its detection + recognition models on first use (~90 MB) to
``~/.EasyOCR``; after that it runs fully offline on CPU.
"""

from __future__ import annotations

import string

import numpy as np

# Character set for the target captchas: uppercase letters + digits.
# Edit this if your captcha uses lowercase or excludes ambiguous chars (0/O, 1/I).
DEFAULT_ALLOWLIST = string.ascii_uppercase + string.digits

_READER = None  # lazily-created singleton; building a Reader is slow.


def _get_reader():
    global _READER
    if _READER is None:
        import easyocr  # imported lazily so the rest of the package loads without it

        _READER = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _READER


def recognize(
    image: np.ndarray,
    allowlist: str = DEFAULT_ALLOWLIST,
    expected_length: int | None = None,
) -> str:
    """Read the text in a (preferably preprocessed) captcha image.

    Parameters
    ----------
    image           : numpy image (grayscale or RGB). Pass the output of
                      ``preprocess.preprocess`` for best results.
    allowlist       : characters the recognizer is permitted to output.
    expected_length : if set, results whose length matches are preferred, and a
                      too-long result is trimmed toward this length.
    """
    reader = _get_reader()

    # detail=1 keeps confidences; paragraph=False keeps each detected chunk apart.
    results = reader.readtext(
        image,
        allowlist=allowlist,
        detail=1,
        paragraph=False,
        # Tuned for one horizontal word rather than scene text:
        text_threshold=0.6,
        low_text=0.3,
        mag_ratio=1.5,
        contrast_ths=0.1,
        adjust_contrast=0.7,
    )

    if not results:
        return ""

    # Order detected chunks left-to-right and join them into one string.
    def left_x(box):
        return min(pt[0] for pt in box)

    results.sort(key=lambda r: left_x(r[0]))
    text = "".join(r[1] for r in results)
    text = "".join(ch for ch in text.upper() if ch in allowlist)

    if expected_length and len(text) > expected_length:
        text = text[:expected_length]
    return text
