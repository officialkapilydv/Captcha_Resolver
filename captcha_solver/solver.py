"""High-level API: turn a captcha (file, bytes, PIL image, or URL) into text."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from . import fetch
from .preprocess import preprocess, save_debug
from .recognizer import DEFAULT_ALLOWLIST, recognize


class CaptchaSolver:
    """Reusable solver. Create once (loads the OCR model lazily) and call often."""

    def __init__(
        self,
        allowlist: str = DEFAULT_ALLOWLIST,
        expected_length: int | None = None,
        use_preprocess: bool = False,
        preprocess_kwargs: dict | None = None,
        backend: str = "easyocr",
        groq_model: str | None = None,
        groq_api_key: str | None = None,
        groq_reasoning: bool = False,
    ):
        # backend:
        #   "easyocr" -> local pretrained OCR (free, offline, moderate accuracy)
        #   "groq"    -> Groq-hosted vision model (needs GROQ_API_KEY; higher
        #                accuracy on hard captchas, small per-call cost)
        #
        # Note: EasyOCR is a deep-learning recognizer trained on natural color
        # text, so it usually reads the RAW color captcha better than a
        # binarized one (binarizing fragments strokes). Hence use_preprocess
        # defaults to False. Turn it on if your captcha's noise is heavy enough
        # that raw OCR struggles -- test both with `solve.py --compare`.
        self.allowlist = allowlist
        self.expected_length = expected_length
        self.use_preprocess = use_preprocess
        self.preprocess_kwargs = preprocess_kwargs or {}
        self.backend = backend
        self.groq_model = groq_model
        self.groq_api_key = groq_api_key
        self.groq_reasoning = groq_reasoning

    def solve(self, image, debug_path: str | None = None) -> str:
        """Solve any supported input: path, PIL.Image, numpy array, or raw bytes."""
        pil = _as_pil(image)

        if self.use_preprocess:
            clean = preprocess(pil, **self.preprocess_kwargs)
        else:
            clean = np.array(pil.convert("RGB"))

        if debug_path:
            arr = clean if clean.ndim == 2 else clean[:, :, ::-1]  # RGB->BGR for cv2 write
            save_debug(arr, debug_path)

        if self.backend == "groq":
            from .groq_recognizer import recognize_groq, DEFAULT_MODEL

            return recognize_groq(
                clean,
                allowlist=self.allowlist,
                expected_length=self.expected_length,
                model=self.groq_model or DEFAULT_MODEL,
                api_key=self.groq_api_key,
                # reasoning off = direct answer (fast, cheap, always returns);
                # reasoning on = model thinks step by step (a bit more accurate,
                # many more tokens, slower, heavier on rate limits).
                reasoning_effort=None if self.groq_reasoning else "none",
            )

        return recognize(clean, allowlist=self.allowlist, expected_length=self.expected_length)

    def solve_url(self, url: str, debug_path: str | None = None, verify: bool = True) -> str:
        return self.solve(fetch.fetch_bytes(url, verify=verify), debug_path=debug_path)

    def solve_page(self, page_url: str, debug_path: str | None = None, verify: bool = True) -> str:
        return self.solve(fetch.fetch_from_page(page_url, verify=verify), debug_path=debug_path)


def _as_pil(image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image
    if isinstance(image, (bytes, bytearray)):
        return Image.open(io.BytesIO(bytes(image)))
    if isinstance(image, np.ndarray):
        return Image.fromarray(image)
    # path-like
    return Image.open(str(image))


# --- Convenience one-shot functions (each builds a default solver) -----------

def solve_image(path, **kwargs) -> str:
    return CaptchaSolver(**kwargs).solve(path)


def solve_bytes(data: bytes, **kwargs) -> str:
    return CaptchaSolver(**kwargs).solve(data)


def solve_url(url: str, **kwargs) -> str:
    return CaptchaSolver(**kwargs).solve_url(url)
