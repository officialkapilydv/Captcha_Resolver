#!/usr/bin/env python
"""Solve the ITAT case-status captcha in a loop until it is accepted.

Flow (all inside one real browser session, so cookies/captcha stay in sync):
  1. Open the case-status page.
  2. Screenshot the captcha image exactly as shown and solve it (Groq by default).
  3. Type the answer into the Captcha field.
  4. Verify it against the site's own check endpoint (POST /Ajax/checkCaptcha,
     which replies {"rslt":"true"|"false"}).
  5. If wrong, click refresh to load a new captcha and go back to step 2.
  6. Stop when the site accepts it (or after --max-attempts).

This only *checks* the captcha (the same call the site makes when you press
Search); it does not run any real case search.

Setup once:
    python -m pip install playwright
    python -m playwright install chromium

Examples:
    python itat_captcha_loop.py                 # Groq, up to 10 tries
    python itat_captcha_loop.py --easyocr
    python itat_captcha_loop.py --reasoning --headed
"""

from __future__ import annotations

import argparse
import string
import sys
from pathlib import Path

PAGE_URL = "https://itat.gov.in/judicial/casestatus"
CHECK_URL = "https://itat.gov.in/Ajax/checkCaptcha"


def _wait_captcha_loaded(page, timeout=15000):
    page.wait_for_function(
        "() => { const i = document.getElementById('captchaImage');"
        " return i && i.complete && i.naturalWidth > 0; }",
        timeout=timeout,
    )


def _refresh_captcha(page, nonce: int):
    # Reload the captcha image with a cache-buster so the browser really refetches
    # (the site's own refresh reuses the same URL, which can be served from cache).
    page.evaluate(
        "(t) => { const i = document.getElementById('captchaImage');"
        " i.src = '/captcha/show?t=' + t; }",
        nonce,
    )
    _wait_captcha_loaded(page)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Solve the ITAT captcha with verify-and-retry.")
    p.add_argument("--page", default=PAGE_URL)
    p.add_argument("--out", default="shots")
    p.add_argument("--length", type=int, default=6)
    p.add_argument("--max-attempts", type=int, default=10)
    p.add_argument("--easyocr", action="store_true", help="use local EasyOCR instead of Groq")
    p.add_argument("--reasoning", action="store_true", help="enable Groq step-by-step reasoning")
    p.add_argument("--headed", action="store_true", help="show the browser window")
    args = p.parse_args(argv)

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("Playwright not installed. Run:\n"
              "  python -m pip install playwright\n"
              "  python -m playwright install chromium", file=sys.stderr)
        return 1

    from captcha_solver import CaptchaSolver

    solver = CaptchaSolver(
        allowlist=string.ascii_letters + string.digits,   # ITAT captcha is mixed-case
        expected_length=args.length,
        backend="easyocr" if args.easyocr else "groq",
        groq_reasoning=args.reasoning,
    )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=not args.headed)
        ctx = browser.new_context(ignore_https_errors=True, viewport={"width": 1280, "height": 900})
        page = ctx.new_page()
        print(f"opening {args.page} ...")
        page.goto(args.page, wait_until="domcontentloaded", timeout=45000)
        try:
            page.wait_for_load_state("networkidle", timeout=12000)
        except Exception:
            pass
        page.wait_for_selector("#captchaImage")

        solved = None
        for attempt in range(1, args.max_attempts + 1):
            _wait_captcha_loaded(page)
            shot = out / f"attempt_{attempt:02d}.png"
            page.query_selector("#captchaImage").screenshot(path=str(shot))

            guess = solver.solve(str(shot))
            page.fill("#captcha", guess)

            # Ask the site itself whether this captcha is right. Run the request
            # from INSIDE the page via fetch so it uses the page's own session
            # cookie -- the same session that generated the captcha we just read.
            raw = page.evaluate(
                "async (val) => {"
                " const r = await fetch('/Ajax/checkCaptcha', {method:'POST',"
                " headers:{'Content-Type':'application/x-www-form-urlencoded'},"
                " body:'captcha=' + encodeURIComponent(val)});"
                " return await r.text(); }",
                guess,
            )
            ok = '"true"' in raw.lower() or raw.strip().lower() in ("true", "1")

            print(f"  attempt {attempt:2d}: guess={guess!r:10} -> {'CORRECT' if ok else 'wrong, refreshing'}")

            if ok:
                solved = guess
                page.fill("#captcha", guess)
                page.screenshot(path=str(out / "solved.png"), full_page=True)
                break

            _refresh_captcha(page, attempt)
            page.fill("#captcha", "")

        browser.close()

    if solved:
        print(f"\nSUCCESS: captcha accepted by the site = {solved!r}")
        print(f"proof screenshot: {out / 'solved.png'}")
        return 0
    print(f"\nFAILED: no captcha accepted within {args.max_attempts} attempts")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
