"""Quick, no-training captcha OCR: preprocess -> pretrained recognizer -> text."""

from .solver import CaptchaSolver, solve_image, solve_bytes, solve_url

__all__ = ["CaptchaSolver", "solve_image", "solve_bytes", "solve_url"]
