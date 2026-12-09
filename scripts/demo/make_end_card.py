"""Render the VOIX closing card as a 1920x1080 PNG.

Uses the running web app so the Inter font and the real brand asset are exactly
the ones the product uses.  The page is covered by a fixed overlay, so nothing
from the live site leaks into the screenshot.

    python scripts/demo/make_end_card.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "results" / "demo" / "build" / "end_card.png"

CARD_HTML = """
<div id="__voix_end_card" style="
  position: fixed; inset: 0; z-index: 2147483647;
  background: #ffffff; color: #000000;
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  font-family: Inter, ui-sans-serif, system-ui, sans-serif;
  -webkit-font-smoothing: antialiased;
">
  <img src="/brand/voix-logo-blue.png" alt="" style="height: 212px; width: auto;" />
  <p style="
    margin: 46px 0 0; font-size: 46px; font-weight: 600;
    letter-spacing: -0.035em; line-height: 1.1; text-align: center;
  ">A face is a hint. The voice is generated.</p>
  <p style="
    margin: 18px 0 0; font-size: 18px; font-weight: 400;
    letter-spacing: 0.01em; color: #717886; text-align: center;
  ">Research demo &middot; Synthetic voices, not impersonation.</p>
  <p style="
    margin: 64px 0 0; font-size: 13px; font-weight: 500;
    letter-spacing: 0.06em; color: #999999; text-align: center;
  ">github.com/AdityaWagh19/Voix-F2S-System</p>
</div>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Render the VOIX closing card.")
    parser.add_argument("--base-url", default="http://localhost:3001")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    out = args.out if args.out.is_absolute() else ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        page.goto(args.base_url, wait_until="networkidle", timeout=60_000)
        page.evaluate("document.fonts.ready")
        page.evaluate(
            """(html) => {
                document.getElementById('__voix_end_card')?.remove();
                const holder = document.createElement('div');
                holder.innerHTML = html;
                document.body.appendChild(holder.firstElementChild);
                document.documentElement.style.overflow = 'hidden';
            }""",
            CARD_HTML,
        )
        page.wait_for_timeout(400)
        page.locator("#__voix_end_card img").evaluate(
            """(img) => new Promise((resolve) => {
                if (img.complete && img.naturalWidth > 0) return resolve(true);
                img.addEventListener('load', () => resolve(true), { once: true });
                img.addEventListener('error', () => resolve(false), { once: true });
            })"""
        )
        page.screenshot(path=str(out), type="png")
        browser.close()

    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
