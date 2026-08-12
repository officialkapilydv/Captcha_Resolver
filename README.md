# Captcha OCR

Reads the text out of a distorted captcha image (characters over colored scratch
lines). Fetch a captcha from a file, an image URL, or a login page, then recognize
it with one of two backends:

```
image / URL  ->  [ EasyOCR (local)  or  Groq vision model ]  ->  "9v1aJq"
```

- **EasyOCR** — local, free, offline. Good for clean/simple captchas; on hard
  ones (heavy noise, mixed case) it typically gets ~half the characters.
- **Groq vision model** *(recommended for hard captchas)* — sends the image to a
  Groq-hosted model. Much higher accuracy; needs a free API key and a small
  per-call cost.

## Install

```bash
python -m pip install -r requirements.txt
```

No extra packages are needed for the Groq backend (it uses `requests`).

## Set up the Groq backend

1. Get a key at <https://console.groq.com> (free tier available).
2. Copy `.env.example` to `.env` and paste your key:
   ```
   GROQ_API_KEY=gsk_your_key_here
   ```
   (`.env` is gitignored so the key won't be committed. You can instead
   `export GROQ_API_KEY=...` / `$env:GROQ_API_KEY=...`.)

## Use it

**Local EasyOCR on an image:**
```bash
python solve.py path/to/captcha.png --length 6
```

**Groq vision model** (add `--groq`):
```bash
python solve.py path/to/captcha.png --length 6 --allowlist mixed --groq
```

**Solve straight from the live ITAT captcha endpoint** (mixed case, and the site
has a broken TLS cert chain so `--insecure` is required):
```bash
python solve.py --url https://itat.gov.in/captcha/show --allowlist mixed --length 6 --insecure --groq
```

**Point at a login page** (scans the HTML for a captcha `<img>`):
```bash
python solve.py --page https://example.com/login --length 6 --groq
```

**Screenshot a live page and solve its captcha** (for JavaScript-rendered pages
like the ITAT case-status page — uses a real headless browser). One-time setup:
```bash
python -m pip install playwright
python -m playwright install chromium
```
Then:
```bash
python browser_solve.py --page https://itat.gov.in/judicial/casestatus --groq
```
This saves `shots/page.png` (the whole page) and `shots/captcha.png` (the exact
captcha shown), and prints the solved text — the screenshot and the answer are
guaranteed to be the same captcha.

**Solve-verify-retry loop (ITAT case-status page):**
```bash
python itat_captcha_loop.py --max-attempts 10
```
Reads the captcha, types it into the field, and asks the site's own check
endpoint (`POST /Ajax/checkCaptcha` → `{"rslt":"true"|"false"}`) whether it's
correct. If wrong, it clicks refresh and tries the next one — so even at ~50%
per-attempt accuracy it lands a correct captcha within a couple of tries. It only
*checks* the captcha (no real case search is run). Add `--reasoning` or
`--easyocr` to change the recognizer. Proof screenshot saved to `shots/solved.png`.

## From Python

```python
from captcha_solver import CaptchaSolver

# local EasyOCR
ocr = CaptchaSolver(expected_length=6)
print(ocr.solve("captcha.png"))

# Groq vision model (reads GROQ_API_KEY from env / .env)
import string
groq = CaptchaSolver(expected_length=6, allowlist=string.ascii_letters + string.digits,
                     backend="groq")
print(groq.solve_url("https://itat.gov.in/captcha/show", verify=False))  # broken cert chain
```

## Try it without real captchas

Generate look-alike test images (mimics the blue-noise-over-dark-text style):

```bash
python make_sample.py --count 10 --out samples
python solve.py samples/sample_000.png --length 6
```

## Collect captchas from your site

Each GET of a captcha endpoint usually returns a fresh image, so you can build a
sample set (useful later if you decide to train a custom model for higher
accuracy):

```bash
python collect.py --url https://example.com/captcha.png --count 50 --out dataset/raw --solve
```

`--solve` also writes `guesses.csv` with the OCR's guess per image; correct the
`correct` column by hand to turn it into a labeled dataset.

## Files

| File | What it does |
|------|--------------|
| `captcha_solver/recognizer.py`      | EasyOCR backend (local, offline) |
| `captcha_solver/groq_recognizer.py` | Groq vision-model backend (API) |
| `captcha_solver/preprocess.py`      | optional cleanup: strip scratch lines, binarize |
| `captcha_solver/fetch.py`           | download a captcha by URL, or find it on a page (SSL-optional) |
| `captcha_solver/solver.py`          | glue: image/bytes/url → text, backend selector |
| `solve.py`                          | command-line entry point |
| `browser_solve.py`                  | screenshot a live page + solve its captcha (Playwright) |
| `itat_captcha_loop.py`              | ITAT: solve → verify → refresh-and-retry until accepted |
| `collect.py`                        | bulk-download captchas from a site |
| `make_sample.py`                    | generate synthetic captchas for testing |

## What accuracy to expect

**EasyOCR (local):** a pretrained, general OCR, so it has a ceiling on adversarial
captchas. On easy captchas it's fine; on hard ones (heavy noise, mixed case like
the ITAT captcha) it gets **~half the characters** and rarely the whole string.
Common confusions: `2↔Z`, `0↔O`, `1↔I`, `6↔G/8`, `5↔S`. Usable only where the
captcha refreshes on failure and you can retry.

**Groq vision model:** substantially better on hard captchas because it "reads"
the image like a person rather than matching glyph templates. This is the
recommended backend for the ITAT captcha. Accuracy depends on the model and the
captcha; measure it on your own samples (see below).

### Measuring accuracy on your captchas

The captcha refreshes every request, so there's no fixed answer key — label a few
by eye and check:

```bash
python collect.py --url https://itat.gov.in/captcha/show --count 20 --out real --insecure
# open the images, write the true text next to each filename, then compare with:
python solve.py real/captcha_0000.png --allowlist mixed --length 6 --groq
```

## Tuning accuracy (quick wins first)

1. **Use `--groq`** for hard captchas — biggest single accuracy jump.
2. **Set `--length`** to the exact character count — trims stray characters.
3. **Pick the right `--allowlist`**: `mixed` for case-sensitive captchas (ITAT),
   `upper` for uppercase-only, `digits` for numeric. A tighter set = fewer
   confusions.
4. **Try a different Groq model** with `--model` if the default misreads (list at
   <https://console.groq.com/docs/models>).

## Going further: a custom trained model

For the highest possible accuracy on one specific site — free and offline at
inference — train a small CRNN+CTC model. The site runs **CodeIgniter**, whose
captcha generator is open-source, so matched training data can be generated
automatically (no hand-labeling). From such a dataset a CPU-trained model
typically reaches 95%+ exact match. Ask and this repo can be extended with the
generator + a PyTorch training script.

## Legality

Use this only on captchas you're authorized to automate (your own sites, test
environments, accounts where automation is permitted). Bypassing captchas to
abuse a service you don't control may violate its terms of service or the law.
