#!/usr/bin/env python
"""Generate look-alike captchas (dark distorted text + colored scratch lines).

This is only for TESTING the pipeline when you don't yet have real captchas from
your site. It mimics the visual style (blue noise over dark text) so you can
sanity-check preprocessing and OCR end to end.

Examples
--------
    python make_sample.py                       # one image -> sample.png
    python make_sample.py --count 10 --out samples   # 10 images + labels.csv
"""

from __future__ import annotations

import argparse
import random
import string
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

CHARS = string.ascii_uppercase + string.digits
_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
]


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    for path in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def make_captcha(text: str, width: int = 200, height: int = 70, rng: random.Random | None = None) -> Image.Image:
    rng = rng or random
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font = _load_font(int(height * 0.6))

    # Dark, slightly-rotated characters spread across the width.
    step = width / (len(text) + 1)
    for i, ch in enumerate(text):
        char_img = Image.new("RGBA", (int(step) + 20, height), (255, 255, 255, 0))
        ImageDraw.Draw(char_img).text((5, rng.randint(6, 14)), ch, font=font,
                                      fill=(rng.randint(0, 55),) * 3)
        char_img = char_img.rotate(rng.uniform(-15, 15), expand=True, resample=Image.BICUBIC)
        img.paste(char_img, (int(step * i + rng.randint(0, 8)), 0), char_img)

    # Thin light-blue scratch lines (the "colored noise" the preprocessor targets).
    for _ in range(rng.randint(6, 10)):
        pts = [(rng.randint(0, width), rng.randint(0, height)) for _ in range(4)]
        blue = (rng.randint(120, 170), rng.randint(190, 220), rng.randint(230, 255))
        draw.line(pts, fill=blue, width=rng.randint(1, 2))
    return img


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Generate synthetic captchas for testing.")
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--out", default=".", help="output folder (created if missing)")
    p.add_argument("--length", type=int, default=6)
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args(argv)

    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    labels = []
    for i in range(args.count):
        text = "".join(rng.choice(CHARS) for _ in range(args.length))
        img = make_captcha(text, rng=rng)
        name = "sample.png" if args.count == 1 else f"sample_{i:03d}.png"
        img.save(out / name)
        labels.append((name, text))
        print(f"{name}  ->  {text}")

    if args.count > 1:
        with (out / "labels.csv").open("w", encoding="utf-8") as f:
            f.write("filename,text\n")
            for name, text in labels:
                f.write(f"{name},{text}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
