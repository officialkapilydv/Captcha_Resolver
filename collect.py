#!/usr/bin/env python
"""Download many captcha images from a site to build a sample/label set.

Most captcha endpoints return a brand-new image on every GET, so hitting the
same URL N times gives you N distinct captchas. Files are saved to a folder and
(optionally) auto-solved so you have a starting guess to correct by hand.

Examples
--------
    python collect.py --url https://example.com/captcha.png --count 50
    python collect.py --page https://example.com/login --count 50 --out dataset/raw
    python collect.py --url https://example.com/captcha.png --count 30 --solve
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import requests

from captcha_solver import fetch


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Collect captcha images from a website.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--url", help="direct captcha image URL (fresh image per request)")
    src.add_argument("--page", help="page URL to locate the captcha <img> on")

    p.add_argument("--count", type=int, default=50, help="how many images to download")
    p.add_argument("--out", default="dataset/raw", help="output folder")
    p.add_argument("--delay", type=float, default=0.5, help="seconds to wait between requests")
    p.add_argument("--insecure", action="store_true",
                   help="skip HTTPS certificate verification (for sites with a broken cert chain)")
    p.add_argument("--solve", action="store_true",
                   help="also OCR each image and write a guesses.csv (for hand-correcting)")
    args = p.parse_args(argv)
    verify = not args.insecure

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    img_url = args.url
    if args.page:
        img_url = fetch.find_captcha_url(args.page, session=session, verify=verify)
        if not img_url:
            print(f"error: no captcha <img> found on {args.page}", file=sys.stderr)
            return 1
        print(f"found captcha image: {img_url}")

    solver = None
    guesses = []
    if args.solve:
        from captcha_solver import CaptchaSolver  # lazy: loads OCR model
        solver = CaptchaSolver()

    saved = 0
    for i in range(args.count):
        try:
            data = fetch.fetch_bytes(img_url, session=session, verify=verify)
        except Exception as e:  # noqa: BLE001
            print(f"  [{i}] fetch failed: {e}", file=sys.stderr)
            continue

        name = f"captcha_{i:04d}.png"
        (out / name).write_bytes(data)
        saved += 1

        if solver:
            try:
                guess = solver.solve(data)
            except Exception:  # noqa: BLE001
                guess = ""
            guesses.append((name, guess))
            print(f"  [{i}] saved {name}  guess={guess!r}")
        else:
            print(f"  [{i}] saved {name}")

        time.sleep(args.delay)

    if guesses:
        csv_path = out / "guesses.csv"
        with csv_path.open("w", encoding="utf-8") as f:
            f.write("filename,guess,correct\n")
            for name, guess in guesses:
                f.write(f"{name},{guess},\n")
        print(f"\nwrote {csv_path} -- fix the 'correct' column by hand to build labels")

    print(f"\ndone: {saved}/{args.count} images saved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
