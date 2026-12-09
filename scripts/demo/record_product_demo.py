"""Record the raw browser footage for the 60-second VOIX product demo.

This captures the real UI flow at 1600x900 with a visible cursor overlay:

    overview -> face field -> licenses -> playground -> upload -> line
    -> direction -> consent -> live generation -> three take playback

It does not generate the voiceover or do the final edit.  It saves the raw
WebM, the three generated WAVs, and a JSON report with wall-clock marks so the
edit can align the narration and samples.

Prerequisites:

    python -m pip install -e ".[demo]"
    python -m playwright install chromium

The API and web app must be running.  Then:

    python scripts/demo/record_product_demo.py --image inde_demo.jpg

Use ``--rehearse`` to record only the pre-generation scenes, which is useful
for checking pacing without waiting for a full synthesis run.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional

import soundfile as sf
from playwright.sync_api import Page, TimeoutError as PlaywrightTimeoutError, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "results" / "demo" / "raw"

CURSOR_SCRIPT = r"""
(() => {
  const install = () => {
    if (!document.body) {
      window.setTimeout(install, 50);
      return;
    }
    if (document.getElementById("__voix_cursor")) return;

    const style = document.createElement("style");
    style.textContent = `
      #__voix_cursor {
        position: fixed;
        left: 0;
        top: 0;
        width: 0;
        height: 0;
        z-index: 2147483647;
        pointer-events: none;
        transform: translate(-100px, -100px);
      }
      #__voix_cursor .ring {
        position: absolute;
        left: -11px;
        top: -11px;
        width: 22px;
        height: 22px;
        border-radius: 9999px;
        background: rgba(0, 0, 255, 0.14);
        border: 1px solid rgba(0, 0, 255, 0.45);
      }
      #__voix_cursor .dot {
        position: absolute;
        left: -4px;
        top: -4px;
        width: 8px;
        height: 8px;
        border-radius: 9999px;
        background: #111;
        box-shadow: 0 0 0 2px rgba(255, 255, 255, 0.95), 0 2px 6px rgba(0, 0, 0, 0.18);
      }
      .__voix_ripple {
        position: fixed;
        width: 26px;
        height: 26px;
        margin-left: -13px;
        margin-top: -13px;
        border-radius: 9999px;
        border: 1.5px solid rgba(0, 0, 255, 0.6);
        z-index: 2147483647;
        pointer-events: none;
        animation: __voix_ripple 520ms ease-out forwards;
      }
      @keyframes __voix_ripple {
        from { opacity: 0.8; transform: scale(0.35); }
        to { opacity: 0; transform: scale(1.6); }
      }
    `;
    (document.head || document.documentElement).appendChild(style);

    const cursor = document.createElement("div");
    cursor.id = "__voix_cursor";
    cursor.innerHTML = '<div class="ring"></div><div class="dot"></div>';
    document.body.appendChild(cursor);

    window.addEventListener(
      "mousemove",
      (event) => {
        cursor.style.transform = `translate(${event.clientX}px, ${event.clientY}px)`;
      },
      { passive: true },
    );

    window.addEventListener(
      "mousedown",
      (event) => {
        const ripple = document.createElement("div");
        ripple.className = "__voix_ripple";
        ripple.style.left = `${event.clientX}px`;
        ripple.style.top = `${event.clientY}px`;
        document.body.appendChild(ripple);
        window.setTimeout(() => ripple.remove(), 620);
      },
      true,
    );
  };

  install();
})();
"""


def _fail(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(1)


def _pause(page: Page, milliseconds: int) -> None:
    page.wait_for_timeout(milliseconds)


def _move_to(page: Page, locator: Any, steps: int = 24, settle: int = 250) -> None:
    box = locator.bounding_box()
    if box is None:
        return
    x = box["x"] + box["width"] / 2
    y = box["y"] + box["height"] / 2
    page.mouse.move(x, y, steps=steps)
    _pause(page, settle)


def _smooth_scroll(page: Page, locator: Any, offset: int = -90, settle: int = 850) -> None:
    box = locator.bounding_box()
    if box is None:
        locator.scroll_into_view_if_needed()
        _pause(page, settle)
        return
    current = page.evaluate("window.scrollY")
    target = max(0.0, current + box["y"] + offset)
    page.evaluate("(y) => window.scrollTo({ top: y, behavior: 'smooth' })", target)
    _pause(page, settle)


def _smooth_scroll_to_selector(page: Page, selector: str, offset: int = -90, settle: int = 850) -> None:
    box = page.locator(selector).first.bounding_box()
    if box is None:
        page.locator(selector).first.scroll_into_view_if_needed()
        _pause(page, settle)
        return
    current = page.evaluate("window.scrollY")
    target = max(0.0, current + box["y"] + offset)
    page.evaluate("(y) => window.scrollTo({ top: y, behavior: 'smooth' })", target)
    _pause(page, settle)


def _record(args: argparse.Namespace, out_dir: Path, raw_video: Path) -> Dict[str, Any]:
    image = args.image.expanduser().resolve()
    if not image.is_file():
        _fail(f"face image not found: {image}")

    out_dir.mkdir(parents=True, exist_ok=True)
    takes_dir = out_dir / "takes"
    takes_dir.mkdir(parents=True, exist_ok=True)
    anchors_dir = out_dir / "anchors"
    if args.anchors:
        anchors_dir.mkdir(parents=True, exist_ok=True)
        for stale in anchors_dir.glob("*.png"):
            stale.unlink()

    report: Dict[str, Any] = {
        "image": str(image),
        "base_url": args.base_url,
        "direction": "explore",
        "take_count": 3,
        "marks": {},
        "takes": [],
        "anchors_dir": str(anchors_dir) if args.anchors else None,
        "rehearse": bool(args.rehearse),
    }
    started = 0.0

    with tempfile.TemporaryDirectory(prefix="voix-product-demo-") as tmp_name:
        tmp = Path(tmp_name)

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                headless=not args.headed,
                channel=args.browser_channel or None,
            )
            context = browser.new_context(
                viewport={"width": 1600, "height": 900},
                record_video_dir=str(tmp),
                record_video_size={"width": 1600, "height": 900},
            )
            context.add_init_script(CURSOR_SCRIPT)
            page = context.new_page()
            started = time.monotonic()

            def mark(name: str) -> None:
                report["marks"][name] = round(time.monotonic() - started, 3)
                # Optional screenshots for clock calibration. They are slow on
                # the WebGL pages and add dead footage, so they stay off by
                # default.
                if not args.anchors:
                    return
                try:
                    page.screenshot(
                        path=str(anchors_dir / f"{name}.png"),
                        timeout=15_000,
                    )
                except Exception as exc:  # noqa: BLE001 - anchors are diagnostic
                    print(f"warning: anchor screenshot failed for {name}: {exc}", file=sys.stderr)

            try:
                page.goto(args.base_url, wait_until="domcontentloaded", timeout=60_000)
                page.get_by_text("A face is a hint.", exact=True).wait_for(timeout=60_000)
                page.mouse.move(800, 450, steps=16)
                _pause(page, 250)
                mark("overview_loaded")

                hero_cta = page.locator("main").get_by_role("link", name="Open the Playground").first
                _move_to(page, hero_cta, steps=20, settle=250)

                canvas = page.locator("canvas").first
                _smooth_scroll(page, canvas, offset=-160, settle=500)
                box = canvas.bounding_box()
                if box is not None:
                    face_x = box["x"] + box["width"] * 0.27
                    page.mouse.move(face_x, box["y"] + box["height"] * 0.18, steps=18)
                    _pause(page, 150)
                    page.mouse.move(face_x, box["y"] + box["height"] * 0.82, steps=42)
                    _pause(page, 350)
                mark("face_field")

                voice_one = page.get_by_role("button", name=re.compile("Voice 01"))
                voice_two = page.get_by_role("button", name=re.compile("Voice 02"))
                _smooth_scroll(page, voice_one, offset=-260, settle=450)
                _move_to(page, voice_one, steps=18, settle=250)
                _move_to(page, voice_two, steps=22, settle=300)
                mark("waveform_hover")

                read_limits = page.locator("main").get_by_role("link", name="Read the limits").first
                _smooth_scroll(page, read_limits, offset=-220, settle=400)
                _move_to(page, read_limits, steps=20, settle=150)
                read_limits.click()
                page.get_by_role("heading", name=re.compile("Open code")).wait_for(timeout=30_000)
                page.evaluate("window.scrollTo({ top: 0, behavior: 'instant' })")
                _pause(page, 900)
                mark("licenses_loaded")

                cards = [
                    page.locator("article").filter(has_text="MIT.").first,
                    page.locator("article").filter(has_text="Research-only.").first,
                    page.locator("article").filter(has_text="Synthetic.").first,
                ]
                _smooth_scroll(page, cards[1], offset=-240, settle=450)
                for card in cards:
                    _move_to(page, card, steps=18, settle=700)
                _pause(page, 600)
                mark("license_cards")

                nav = page.get_by_role("navigation", name="Primary")
                playground_link = nav.get_by_role("link", name="Playground")
                _move_to(page, playground_link, steps=18, settle=150)
                playground_link.click()
                page.get_by_role("heading", name=re.compile("Hear what a face suggests")).wait_for(
                    timeout=30_000
                )
                _pause(page, 400)
                mark("playground_loaded")

                _smooth_scroll_to_selector(page, "[aria-label='Upload a face image']", offset=-170, settle=450)
                dropzone = page.get_by_role("button", name="Upload a face image")
                _move_to(page, dropzone, steps=20, settle=200)
                page.locator('input[type="file"]').first.set_input_files(str(image))
                _pause(page, 450)
                mark("image_selected")

                preview = page.locator('img[alt="Selected face preview"]')
                preview.wait_for(timeout=30_000)
                _move_to(page, preview, steps=18, settle=250)
                preview_box = preview.bounding_box()
                if preview_box is not None:
                    page.mouse.move(
                        preview_box["x"] + preview_box["width"] * 0.72,
                        preview_box["y"] + preview_box["height"] * 0.3,
                        steps=16,
                    )
                    _pause(page, 180)
                    page.mouse.move(
                        preview_box["x"] + preview_box["width"] * 0.3,
                        preview_box["y"] + preview_box["height"] * 0.72,
                        steps=16,
                    )
                    _pause(page, 350)
                mark("face_metadata")

                continue_line = page.get_by_role("button", name="Continue to the line")
                _smooth_scroll(page, continue_line, offset=-220, settle=400)
                _move_to(page, continue_line, steps=18, settle=150)
                continue_line.click()
                page.locator("#script").wait_for(timeout=30_000)
                _pause(page, 450)
                mark("line_step")

                if args.line:
                    script = page.locator("#script")
                    script.click()
                    script.fill(args.line)
                    _pause(page, 500)

                continue_voices = page.get_by_role("button", name="Continue to voices")
                _smooth_scroll(page, continue_voices, offset=-220, settle=350)
                _move_to(page, continue_voices, steps=18, settle=150)
                continue_voices.click()
                pick_direction = page.get_by_text("Pick a direction", exact=True)
                pick_direction.wait_for(timeout=30_000)
                _smooth_scroll(page, pick_direction, offset=-130, settle=400)
                _pause(page, 200)
                mark("voices_step")

                wider = page.get_by_role("button", name=re.compile("Wider search"))
                _move_to(page, wider, steps=20, settle=250)
                wider.click()
                _pause(page, 250)

                three = page.get_by_role("button", name=re.compile("Three directions"))
                _move_to(page, three, steps=20, settle=180)
                three.click()
                _pause(page, 250)

                consent = page.locator("#consent")
                _smooth_scroll(page, consent, offset=-220, settle=400)
                _move_to(page, consent, steps=14, settle=120)
                consent.click()
                _pause(page, 1050)
                mark("consent_ticked")

                if args.rehearse:
                    _pause(page, 500)
                    mark("rehearse_end")
                    report["status"] = "rehearsed"
                else:
                    generate = page.get_by_role("button", name=re.compile(r"Generate \d+ takes?"))
                    _move_to(page, generate, steps=18, settle=180)
                    with page.expect_response(
                        lambda response: (
                            response.request.method == "POST"
                            and response.url.endswith("/api/voix/jobs")
                        ),
                        timeout=60_000,
                    ) as created_response:
                        generate.click()
                    created = created_response.value.json()
                    job_id = created.get("job_id")
                    if not job_id:
                        _fail(f"job response did not include a job_id: {created}")
                    report["job_id"] = job_id
                    mark("generate_click")

                    generation_started = time.monotonic()
                    page.wait_for_selector("#take-room", timeout=args.generation_timeout * 1000)
                    report["generation_seconds"] = round(time.monotonic() - generation_started, 1)
                    mark("take_room")
                    _pause(page, 250)

                    # Save the real takes before touching playback controls, so a
                    # locator problem can never cost us the generated audio.
                    for index in (1, 2, 3):
                        url = f"{args.base_url}/api/voix/jobs/{job_id}/audio/{index}?download=1"
                        response = context.request.get(url, timeout=60_000)
                        if not response.ok:
                            _fail(
                                f"take {index} download failed: {response.status} "
                                f"{response.text()[:300]}"
                            )
                        path = takes_dir / f"take_{index:02d}.wav"
                        path.write_bytes(response.body())
                        info = sf.info(path)
                        report["takes"].append(
                            {
                                "index": index,
                                "path": str(path),
                                "duration_s": round(float(info.duration), 3),
                                "sample_rate": info.samplerate,
                                "channels": info.channels,
                            }
                        )
                    mark("takes_saved")

                    _smooth_scroll_to_selector(page, "#take-room", offset=-100, settle=450)
                    _pause(page, 300)
                    mark("take_room_visible")

                    for index in (1, 2, 3):
                        play = page.locator(
                            f'#take-room button[aria-label="Play Take {index:02d}"]'
                        ).first
                        _move_to(page, play, steps=18, settle=350)
                        play.click()
                        mark(f"sample_{index:02d}")
                        _pause(page, 4200)

                    download = page.locator(
                        '#take-room a[aria-label="Download Take 03 as WAV"]'
                    ).first
                    if download.count():
                        _smooth_scroll(page, download, offset=-260, settle=400)
                        _move_to(page, download, steps=18, settle=250)
                    _pause(page, 4200)
                    mark("end")
            finally:
                if args.rehearse:
                    page.wait_for_timeout(400)
                video = page.video
                video_path: Optional[Path] = None
                try:
                    if video is not None:
                        video_path = Path(video.path())
                except Exception:  # noqa: BLE001 - video is optional for diagnostics
                    video_path = None

                context.close()
                browser.close()

                if video_path is None or not video_path.is_file():
                    videos = sorted(tmp.glob("*.webm"), key=lambda item: item.stat().st_size)
                    if videos:
                        video_path = videos[-1]
                if video_path is None or not video_path.is_file():
                    _fail("Playwright did not produce a video file")

                raw_video.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(video_path, raw_video)
                report["video"] = str(raw_video)
                report.setdefault("status", "recorded")
                (out_dir / "report.json").write_text(
                    json.dumps(report, indent=2), encoding="utf-8"
                )

    report.setdefault("status", "recorded")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Record raw footage for the 60-second VOIX product demo."
    )
    parser.add_argument(
        "--image",
        required=True,
        type=Path,
        help="Face image to upload in the walkthrough.",
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:3001",
        help="Running web app URL (default: http://localhost:3001).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output directory (default: {DEFAULT_OUT.relative_to(ROOT)}).",
    )
    parser.add_argument(
        "--line",
        default=None,
        help="Optional replacement line. Defaults to the playground's demo line.",
    )
    parser.add_argument(
        "--generation-timeout",
        type=int,
        default=900,
        help="Seconds to wait for synthesis (default: 900).",
    )
    parser.add_argument(
        "--headed",
        action="store_true",
        help="Show the browser while recording.",
    )
    parser.add_argument(
        "--browser-channel",
        default=None,
        help="Optional Playwright browser channel, for example msedge or chrome.",
    )
    parser.add_argument(
        "--rehearse",
        action="store_true",
        help="Record only the pre-generation scenes; no synthesis run.",
    )
    parser.add_argument(
        "--anchors",
        action="store_true",
        help="Save a screenshot at every mark for clock calibration (slow).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print a machine-readable result summary.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    out_dir = args.out_dir.expanduser()
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    raw_video = out_dir / ("product_demo_rehearsal.webm" if args.rehearse else "product_demo_raw.webm")

    try:
        report = _record(args, out_dir, raw_video)
    except PlaywrightTimeoutError as exc:
        _fail(f"timed out while recording: {exc}")
    except Exception as exc:  # noqa: BLE001 - keep the CLI error actionable
        _fail(str(exc))

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"done: {raw_video}")
        if report.get("job_id"):
            print(f"job: {report['job_id']} ({report.get('generation_seconds')} s)")
        for take in report.get("takes", []):
            print(f"  take {take['index']}: {take['duration_s']} s -> {take['path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
