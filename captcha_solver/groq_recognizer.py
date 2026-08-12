"""Recognize a captcha with a Groq-hosted vision model (OpenAI-compatible API).

Groq serves multimodal models that read text out of images. This is usually far
more accurate on hard/distorted captchas than a local pretrained OCR, at the cost
of a network call and per-token billing.

Setup
-----
1. Get an API key from https://console.groq.com  (free tier available).
2. Set it in your environment:
       PowerShell:  $env:GROQ_API_KEY = "gsk_..."
       bash:        export GROQ_API_KEY=gsk_...
   ...or pass api_key=... explicitly.

Default model is ``qwen/qwen3.6-27b`` (Groq's current vision model). Override with
the ``model`` argument if Groq changes their lineup -- list models at
https://console.groq.com/docs/models
"""

from __future__ import annotations

import base64
import io
import os
import re
import string
import time

import requests
from PIL import Image

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "qwen/qwen3.6-27b"

_ALNUM = string.ascii_letters + string.digits


def _resolve_api_key(explicit: str | None) -> str | None:
    """Find the Groq key: explicit arg -> GROQ_API_KEY env -> a local .env file."""
    if explicit:
        return explicit
    if os.environ.get("GROQ_API_KEY"):
        return os.environ["GROQ_API_KEY"]
    # Look for a .env in the current dir or the project root (parent of this file).
    from pathlib import Path

    for base in (Path.cwd(), Path(__file__).resolve().parent.parent):
        env = base / ".env"
        if env.is_file():
            for line in env.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("GROQ_API_KEY"):
                    _, _, val = line.partition("=")
                    return val.strip().strip('"').strip("'") or None
    return None


def _to_png_data_uri(image, min_width: int = 480) -> str:
    """Encode any supported input (path, bytes, PIL, ndarray) as a base64 PNG data URI.

    Small captchas are upscaled to at least ``min_width`` px wide (high-quality
    Lanczos) so the model can resolve fine shape differences between confusable
    characters (Z vs 2, G vs Q, ...).
    """
    if isinstance(image, Image.Image):
        pil = image
    elif isinstance(image, (bytes, bytearray)):
        pil = Image.open(io.BytesIO(bytes(image)))
    elif hasattr(image, "shape"):  # numpy array
        pil = Image.fromarray(image)
    else:  # path-like
        pil = Image.open(str(image))

    pil = pil.convert("RGB")
    if min_width and pil.width < min_width:
        scale = min_width / pil.width
        pil = pil.resize((min_width, max(1, round(pil.height * scale))), Image.LANCZOS)

    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _build_prompt(allowlist: str, expected_length: int | None) -> str:
    case_note = (
        "The captcha is case-SENSITIVE; preserve uppercase/lowercase exactly."
        if any(c.islower() for c in allowlist) and any(c.isupper() for c in allowlist)
        else ""
    )
    len_note = f"It contains exactly {expected_length} characters. " if expected_length else ""
    return (
        "This image is a CAPTCHA: distorted characters overlaid with random noise "
        "lines and dots meant to confuse OCR. Ignore all lines, dots, waves and "
        "background noise; read ONLY the foreground characters, strictly left to "
        "right. "
        f"{len_note}"
        f"The characters are drawn from this set: {allowlist}. "
        f"{case_note} "
        "Look very carefully at each character's exact shape to distinguish "
        "commonly confused pairs -- e.g. Z vs 2 (Z has straight strokes with "
        "sharp corners; 2 has a curved top), G vs Q vs 6 vs 0, O vs 0, S vs 5, "
        "B vs 8, I vs 1, D vs 0, U vs V. "
        "Respond with ONLY the characters you read -- no spaces, no quotes, no "
        "punctuation, no explanation, nothing else."
    )


def _runs(text: str, allow: set[str]) -> list[str]:
    """Maximal contiguous runs of allowed characters, in order of appearance."""
    out, cur = [], ""
    for ch in text:
        if ch in allow:
            cur += ch
        elif cur:
            out.append(cur)
            cur = ""
    if cur:
        out.append(cur)
    return out


def _extract(text: str, allowlist: str, expected_length: int | None) -> str:
    """Pull the captcha string out of the model's reply.

    Instruction-following models put the answer LAST (e.g. "The captcha reads:
    FKJ4G7"), so we prefer the last run of allowed characters -- and, when the
    length is known, the last run of exactly that length.
    """
    allow = set(allowlist)
    # Search the last non-empty line first (the answer usually ends the reply),
    # then fall back to the whole text.
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    for scope in ([lines[-1]] if lines else []) + [text]:
        runs = _runs(scope, allow)
        if not runs:
            continue
        if expected_length:
            exact = [r for r in runs if len(r) == expected_length]
            if exact:
                return exact[-1]
        last = runs[-1]
        return last[:expected_length] if expected_length and len(last) > expected_length else last
    return ""


def solve_math_captcha(image, api_key=None, model: str = DEFAULT_MODEL, timeout: int = 30) -> int | None:
    """Read a MATH captcha (e.g. '5 + 2') and return the computed integer answer.

    The model only *reads* the expression; Python does the arithmetic (exact, and
    no eval of model output). Supports + - x/* and returns None if unreadable.
    """
    api_key = _resolve_api_key(api_key)
    if not api_key:
        raise RuntimeError("No Groq API key (set GROQ_API_KEY, a .env file, or pass api_key=).")

    prompt = (
        "This image is a CAPTCHA showing a short arithmetic question, e.g. '5 + 2' "
        "or '12 - 7'. Ignore any background noise. Read the two numbers and the "
        "operator and reply with ONLY the expression using digits and one of the "
        "operators + - x, like 5+2 or 12-7. No spaces, no '=', no answer, nothing else."
    )
    payload = {
        "model": model, "temperature": 0, "max_tokens": 48, "reasoning_effort": "none",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": _to_png_data_uri(image)}},
        ]}],
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    resp = requests.post(GROQ_URL, headers=headers, json=payload, timeout=timeout)
    if resp.status_code != 200:
        raise RuntimeError(f"Groq API error {resp.status_code}: {resp.text[:200]}")
    text = re.sub(r"<think>.*?</think>", "", resp.json()["choices"][0]["message"]["content"], flags=re.DOTALL)

    m = re.search(r"(\d+)\s*([+\-x*])\s*(\d+)", text)
    if not m:
        return None
    a, op, c = int(m.group(1)), m.group(2), int(m.group(3))
    return a + c if op == "+" else a - c if op == "-" else a * c


def _retry_after_seconds(resp: requests.Response, default: float) -> float:
    """How long to wait after a 429, from the Retry-After header or the message."""
    ra = resp.headers.get("Retry-After")
    if ra:
        try:
            return float(ra)
        except ValueError:
            pass
    m = re.search(r"try again in ([\d.]+)s", resp.text)
    if m:
        return float(m.group(1)) + 0.5
    return default


def recognize_groq(
    image,
    allowlist: str = string.ascii_letters + string.digits,
    expected_length: int | None = None,
    model: str = DEFAULT_MODEL,
    api_key: str | None = None,
    timeout: int = 30,
    max_retries: int = 3,
    reasoning_effort: str | None = "none",
) -> str:
    """Read a captcha image via a Groq vision model and return the text.

    ``reasoning_effort="none"`` disables the model's <think> step so it answers
    directly -- for a short captcha string that is faster, far cheaper on tokens
    (which matters on Groq's rate-limited free tier), and avoids the answer being
    truncated inside a long reasoning block. Pass None to let the model reason.

    On HTTP 429 (rate limit) it waits the server-advised time and retries up to
    ``max_retries`` times before giving up.
    """
    api_key = _resolve_api_key(api_key)
    if not api_key:
        raise RuntimeError(
            "No Groq API key. Set GROQ_API_KEY in your environment, put it in a "
            ".env file (GROQ_API_KEY=gsk_...), or pass api_key=..."
        )

    data_uri = _to_png_data_uri(image)
    payload = {
        "model": model,
        "temperature": 0,
        # With reasoning off the answer is a handful of tokens, so cap tight --
        # a big reservation needlessly eats the per-minute token limit (TPM) and
        # causes 429s. With reasoning on, leave room for the <think> block.
        "max_tokens": 2048 if reasoning_effort is None else 48,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _build_prompt(allowlist, expected_length)},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            }
        ],
    }
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    for attempt in range(max_retries + 1):
        resp = requests.post(GROQ_URL, headers=headers, json=payload, timeout=timeout)
        if resp.status_code == 429 and attempt < max_retries:
            time.sleep(_retry_after_seconds(resp, default=8.0 * (attempt + 1)))
            continue
        break

    if resp.status_code != 200:
        raise RuntimeError(f"Groq API error {resp.status_code}: {resp.text[:300]}")

    content = resp.json()["choices"][0]["message"]["content"]
    # Reasoning models wrap their thinking in <think>...</think>; drop it so the
    # parser only sees the final answer. Also drop an unterminated block (would
    # only happen if the response was still truncated).
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)
    content = re.sub(r"<think>.*$", "", content, flags=re.DOTALL)
    return _extract(content, allowlist, expected_length)
