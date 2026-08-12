#!/usr/bin/env python
"""Open a real page in a browser, screenshot it, and solve its captcha.

Unlike solve.py --page (which reads the raw HTML), this drives a headless
Chromium via Playwright, so it works even when the captcha is injected by
JavaScript. It screenshots the captcha element exactly as rendered, so the
saved image and the solved text are guaranteed to match.

Setup (one time):
    python -m pip install playwright
    python -m playwright install chromium

Examples:
    python browser_solve.py                       # ITAT case-status page, Groq
    python browser_solve.py --page https://itat.gov.in/judicial/casestatus --groq
    python browser_solve.py --out shots --easyocr
"""

from __future__ import annotations

import argparse
import string
import sys
from pathlib import Path

DEFAULT_PAGE = "https://itat.gov.in/judicial/casestatus"

# Selectors tried in order to locate the captcha <img>.
CAPTCHA_SELECTORS = [
    'img[src*="captcha" i]',
    'img[id*="captcha" i]',
    'img[class*="captcha" i]',
    'img[alt*="captcha" i]',
]


def find_captcha_image(page):
    """Return a Playwright locator for the captcha image, or None."""
    for sel in CAPTCHA_SELECTORS:
        loc = page.locator(sel).first
        if loc.count() > 0:
            try:
                loc.wait_for(state="visible", timeout=3000)
                return loc
            except Exception:
                continue

    # Fallback: pick the <img> whose size looks like a captcha (wide-ish, short),
    # excluding tiny icons and big logos.
    handles = page.query_selector_all("img")
    best, best_area = None, 0
    for h in handles:
        box = h.bounding_box()
        if not box:
            continue
        w, ht = box["width"], box["height"]
        if 70 <= w <= 320 and 20 <= ht <= 90 and w > ht:
            area = w * ht
            if area > best_area:
                best, best_area = h, area
    return best


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Screenshot a page and solve its captcha via a real browser.")
    p.add_argument("--page", default=DEFAULT_PAGE, help="page URL to open")
    p.add_argument("--out", default="shots", help="output folder for screenshots")
    p.add_argument("--allowlist", default="mixed", help="upper|lower|mixed|digits or literal chars")
    p.add_argument("--length", type=int, default=6, help="expected captcha length")
    p.add_argument("--groq", action="store_true", help="solve with Groq vision model (default)")
    p.add_argument("--easyocr", action="store_true", help="solve with local EasyOCR instead")
    p.add_argument("--reasoning", action="store_true", help="enable Groq step-by-step reasoning")
    p.add_argument("--headed", action="store_true", help="show the browser window (debug)")
    args = p.parse_args(argv)

    presets = {
        "upper": string.ascii_uppercase + string.digits,
        "lower": string.ascii_lowercase + string.digits,
        "mixed": string.ascii_letters + string.digits,
        "digits": string.digits,
    }
    allowlist = presets.get(args.allowlist, args.allowlist)
    backend = "easyocr" if args.easyocr else "groq"

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("Playwright not installed. Run:\n"
              "  python -m pip install playwright\n"
              "  python -m playwright install chromium", file=sys.stderr)
        return 1

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=not args.headed)
        # ignore_https_errors handles itat.gov.in's incomplete certificate chain.
        context = browser.new_context(ignore_https_errors=True, viewport={"width": 1280, "height": 900})
        page = context.new_page()
        print(f"opening {args.page} ...")
        page.goto(args.page, wait_until="domcontentloaded", timeout=45000)
        try:
            page.wait_for_load_state("networkidle", timeout=15000)
        except Exception:
            pass  # some pages keep long-poll connections open; proceed anyway

        page_png = out / "page.png"
        page.screenshot(path=str(page_png), full_page=True)
        print(f"saved page screenshot -> {page_png}")

        loc = find_captcha_image(page)
        if loc is None:
            print("error: could not locate the captcha image on the page", file=sys.stderr)
            browser.close()
            return 2

        captcha_png = out / "captcha.png"
        loc.screenshot(path=str(captcha_png))
        print(f"saved captcha image   -> {captcha_png}")
        browser.close()

    # Solve the exact captcha we screenshotted.
    from captcha_solver import CaptchaSolver

    solver = CaptchaSolver(
        allowlist=allowlist,
        expected_length=args.length,
        backend=backend,
        groq_reasoning=args.reasoning,
    )
    text = solver.solve(str(captcha_png))
    print(f"\nCAPTCHA SOLVED ({backend}): {text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
