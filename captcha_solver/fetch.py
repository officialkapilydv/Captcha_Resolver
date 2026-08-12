"""Fetch captcha images from a website.

Three common cases are handled:

1. The captcha is served at a stable image endpoint (each GET returns a fresh
   captcha) -- use ``fetch_bytes(url)``.
2. The captcha ``<img>`` src is embedded as a base64 ``data:`` URI -- also handled
   by ``fetch_bytes``.
3. You only have the page URL -- ``find_captcha_url(page_url)`` scans the HTML for
   an ``<img>`` whose id/class/src/alt mentions "captcha" and returns its URL.

Note: pages that build the captcha with JavaScript after load won't expose the
image in the raw HTML. For those you need a real browser (Selenium/Playwright);
this module intentionally stays dependency-light (requests + stdlib only).
"""

from __future__ import annotations

import base64
import re
from html.parser import HTMLParser
from urllib.parse import urljoin

import requests

try:  # quiet the warning that requests prints when verify=False
    from urllib3.exceptions import InsecureRequestWarning
    import urllib3
except Exception:  # pragma: no cover
    InsecureRequestWarning = None
    urllib3 = None

_DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/125.0 Safari/537.36"
    )
}


def fetch_bytes(
    url: str,
    session: requests.Session | None = None,
    timeout: int = 20,
    verify: bool = True,
) -> bytes:
    """Return the raw image bytes for a captcha image URL or ``data:`` URI.

    Set ``verify=False`` for sites with a broken/incomplete TLS certificate chain
    (common on some government sites, e.g. an "unable to get local issuer
    certificate" error). This disables HTTPS certificate checking for the request.
    """
    if url.startswith("data:"):
        # e.g. data:image/png;base64,iVBORw0KGgo...
        header, _, payload = url.partition(",")
        if ";base64" in header:
            return base64.b64decode(payload)
        return payload.encode("utf-8")

    if not verify and urllib3 is not None:
        urllib3.disable_warnings(InsecureRequestWarning)

    http = session or requests
    resp = http.get(url, headers=_DEFAULT_HEADERS, timeout=timeout, verify=verify)
    resp.raise_for_status()
    return resp.content


class _ImgFinder(HTMLParser):
    def __init__(self):
        super().__init__()
        self.imgs: list[dict] = []

    def handle_starttag(self, tag, attrs):
        if tag == "img":
            self.imgs.append({k: (v or "") for k, v in attrs})


def find_captcha_url(
    page_url: str,
    session: requests.Session | None = None,
    timeout: int = 20,
    verify: bool = True,
) -> str | None:
    """Scan a page's HTML and return the best-guess captcha image URL, or None.

    Ranks ``<img>`` tags by how strongly their attributes mention "captcha".
    Returns an absolute URL (relative srcs are joined against ``page_url``).
    """
    if not verify and urllib3 is not None:
        urllib3.disable_warnings(InsecureRequestWarning)

    http = session or requests
    resp = http.get(page_url, headers=_DEFAULT_HEADERS, timeout=timeout, verify=verify)
    resp.raise_for_status()

    finder = _ImgFinder()
    finder.feed(resp.text)

    pattern = re.compile(r"captcha", re.IGNORECASE)
    best, best_score = None, 0
    for img in finder.imgs:
        blob = " ".join(f"{k}={v}" for k, v in img.items())
        score = len(pattern.findall(blob))
        # Weight id/class/alt matches a little higher than a src-only match.
        for key in ("id", "class", "alt", "name"):
            if key in img and pattern.search(img[key]):
                score += 2
        if score > best_score and img.get("src"):
            best, best_score = img["src"], score

    if not best:
        return None
    return urljoin(page_url, best)


def fetch_from_page(
    page_url: str,
    session: requests.Session | None = None,
    timeout: int = 20,
    verify: bool = True,
) -> bytes:
    """Locate the captcha image on a page and return its bytes."""
    img_url = find_captcha_url(page_url, session=session, timeout=timeout, verify=verify)
    if not img_url:
        raise ValueError(f"No captcha <img> found in the HTML of {page_url}")
    return fetch_bytes(img_url, session=session, timeout=timeout, verify=verify)
