#!/usr/bin/env python
"""Solve a captcha from a local image file, an image URL, or a web page.

Examples
--------
    python solve.py samples/captcha1.png
    python solve.py --url https://example.com/captcha.png
    python solve.py --page https://example.com/login
    python solve.py samples/captcha1.png --length 6 --debug out.png
    python solve.py samples/captcha1.png --preprocess      # clean before OCR
    python solve.py samples/captcha1.png --compare         # raw vs cleaned
"""

from __future__ import annotations

import argparse
import sys

import string

from captcha_solver import CaptchaSolver
from captcha_solver.recognizer import DEFAULT_ALLOWLIST

# Named character-set presets you can pass to --allowlist (or give raw characters).
ALLOWLIST_PRESETS = {
    "upper": string.ascii_uppercase + string.digits,
    "lower": string.ascii_lowercase + string.digits,
    "mixed": string.ascii_letters + string.digits,
    "digits": string.digits,
    "letters": string.ascii_letters,
}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Quick captcha OCR (preprocess + pretrained recognizer).")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("image", nargs="?", help="path to a local captcha image")
    src.add_argument("--url", help="direct URL of a captcha image (or a data: URI)")
    src.add_argument("--page", help="page URL to scan for a captcha <img>")

    p.add_argument("--allowlist", default="upper",
                   help="characters the OCR may output: a preset "
                        "(upper|lower|mixed|digits|letters) or a literal string. "
                        "Default 'upper' = A-Z0-9; use 'mixed' for case-sensitive captchas.")
    p.add_argument("--length", type=int, default=None,
                   help="expected number of characters (helps trim noise)")
    p.add_argument("--insecure", action="store_true",
                   help="skip HTTPS certificate verification (for sites with a broken cert chain)")
    p.add_argument("--groq", action="store_true",
                   help="use a Groq vision model instead of local OCR (needs GROQ_API_KEY)")
    p.add_argument("--model", default=None,
                   help="Groq model id (default: qwen/qwen3.6-27b)")
    p.add_argument("--api-key", default=None,
                   help="Groq API key (else read from GROQ_API_KEY env var)")
    p.add_argument("--reasoning", action="store_true",
                   help="let the Groq model think step-by-step (slightly more accurate, "
                        "many more tokens/slower; default is a fast direct answer)")
    p.add_argument("--preprocess", action="store_true",
                   help="clean the image (strip color noise, binarize) before OCR; "
                        "try this only if raw OCR is poor on your captcha")
    p.add_argument("--compare", action="store_true",
                   help="print BOTH raw and cleaned results so you can pick what works")
    p.add_argument("--debug", metavar="PATH",
                   help="save the preprocessed image here to inspect it")
    args = p.parse_args(argv)
    allowlist = ALLOWLIST_PRESETS.get(args.allowlist, args.allowlist)

    def load_bytes_or_path():
        """Resolve the chosen source to something CaptchaSolver.solve accepts."""
        verify = not args.insecure
        if args.url:
            from captcha_solver import fetch
            return fetch.fetch_bytes(args.url, verify=verify)
        if args.page:
            from captcha_solver import fetch
            return fetch.fetch_from_page(args.page, verify=verify)
        return args.image

    try:
        source = load_bytes_or_path()

        if args.compare:
            raw = CaptchaSolver(allowlist=allowlist, expected_length=args.length,
                                use_preprocess=False)
            clean = CaptchaSolver(allowlist=allowlist, expected_length=args.length,
                                  use_preprocess=True)
            print(f"raw     : {raw.solve(source)}")
            print(f"cleaned : {clean.solve(source, debug_path=args.debug)}")
            return 0

        solver = CaptchaSolver(
            allowlist=allowlist,
            expected_length=args.length,
            use_preprocess=args.preprocess,
            backend="groq" if args.groq else "easyocr",
            groq_model=args.model,
            groq_api_key=args.api_key,
            groq_reasoning=args.reasoning,
        )
        print(solver.solve(source, debug_path=args.debug))
    except Exception as e:  # noqa: BLE001 - surface a clean message to the CLI user
        print(f"error: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
