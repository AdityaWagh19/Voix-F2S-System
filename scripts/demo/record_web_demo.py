"""Record a polished walkthrough of the VOIX web playground.

The script drives the same browser flow a person uses: upload a face, keep or
edit the line, hover the blue direction cards, generate takes, and play the
first result.  Playwright records the browser to WebM; ffmpeg then removes the
long synthesis wait (sped up as a short time-lapse), muxes the first generated
WAV, and writes a compact MP4.

Prerequisites:

    python -m pip install -e ".[demo]"
    python -m playwright install chromium

The API and web app must already be running.  For the local release demo:

    python -m voix serve --host 127.0.0.1 --port 8000
    cd web
    npm run start -- --port 3001

Then record:

    python scripts/demo/record_web_demo.py --image inde_demo.jpg

The generated video is written to ``results/demo/frontend_walkthrough.mp4`` by
default.  ``*.mp4`` is ignored by git, so the output does not pollute releases.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "results" / "demo" / "frontend_walkthrough.mp4"
DIRECTIONS = {
    "stable": "One clear read",
    "explore": "Three directions",
    "wide": "Wider search",
}


def _fail(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(1)


def _read_json(url: str, timeout: float = 20.0) -> Dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object from {url}")
    return payload


def _find_ffmpeg() -> Optional[str]:
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        import imageio_ffmpeg
    except ImportError:
        return None
    return imageio_ffmpeg.get_ffmpeg_exe()


def _probe_duration(ffmpeg: str, path: Path) -> float:
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", result.stderr)
    if match is None:
        raise RuntimeError(f"could not read duration from {path}")
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _build_filter(
    total: float,
    wait_start: float,
    wait_end: float,
    speedup: float,
) -> Tuple[str, List[float], float]:
    """Return an ffmpeg video filter, segment durations, and the result cut.

    ``result_cut`` is the raw-video timestamp where the result segment starts,
    or ``0.0`` when no wait segment was removed.
    """
    if wait_end - wait_start <= 10.0:
        return (
            f"[0:v]trim=start=0:end={total:.3f},setpts=PTS-STARTPTS,fps=30[v0]",
            [total],
            0.0,
        )

    cut_a = _clip(wait_start + 4.0, 0.5, max(0.5, total - 1.0))
    cut_b = _clip(wait_end - 1.0, cut_a + 0.5, total)
    speed = max(1.5, float(speedup))
    durations = [cut_a, (cut_b - cut_a) / speed, total - cut_b]
    filters = [
        f"[0:v]trim=start=0:end={cut_a:.3f},setpts=PTS-STARTPTS,fps=30[v0]",
        (
            f"[0:v]trim=start={cut_a:.3f}:end={cut_b:.3f},"
            f"setpts=(PTS-STARTPTS)/{speed:.3f},fps=30[v1]"
        ),
        (
            f"[0:v]trim=start={cut_b:.3f}:end={total:.3f},"
            "setpts=PTS-STARTPTS,fps=30[v2]"
        ),
        "[v0][v1][v2]concat=n=3:v=1:a=0[v]",
    ]
    return ";".join(filters), durations, cut_b


def _render_video(
    raw: Path,
    output: Path,
    wait_start: float,
    wait_end: float,
    play_time: float,
    audio: Optional[Path],
    speedup: float,
    keep_webm: bool,
) -> None:
    ffmpeg = _find_ffmpeg()
    if ffmpeg is None:
        fallback = output.with_suffix(".webm")
        shutil.copyfile(raw, fallback)
        print(f"ffmpeg not found; kept unedited video at {fallback}")
        return

    total = _probe_duration(ffmpeg, raw)
    video_filter, durations, result_cut = _build_filter(
        total, wait_start, wait_end, speedup
    )
    final_duration = sum(durations)
    final_audio = bool(audio and audio.is_file())

    if keep_webm:
        raw_copy = output.with_name(f"{output.stem}-raw.webm")
        shutil.copyfile(raw, raw_copy)
        print(f"raw recording: {raw_copy}")

    command = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(raw)]
    if final_audio:
        command += ["-i", str(audio)]

    full_filter = video_filter
    if final_audio:
        # Start the WAV at the Play click.  When the synthesis wait was cut,
        # the result segment starts at ``result_cut`` in the raw recording.
        result_start = sum(durations[:-1]) if result_cut else 0.0
        audio_offset = (
            result_start + (play_time - result_cut) if result_cut else play_time
        )
        delay_ms = max(0, int(audio_offset * 1000))
        full_filter += f";[1:a]adelay={delay_ms}|{delay_ms},apad[a]"

    command += ["-filter_complex", full_filter, "-map", "[v]"]
    if final_audio:
        command += ["-map", "[a]", "-t", f"{final_duration:.3f}"]
        command += ["-c:a", "aac", "-b:a", "160k"]
    else:
        command += ["-an"]

    command += [
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        fallback = output.with_suffix(".webm")
        shutil.copyfile(raw, fallback)
        raise RuntimeError(
            "ffmpeg failed; unedited video kept at "
            f"{fallback}\n{result.stderr.strip()[-1200:]}"
        )
    print(f"video: {output} ({final_duration:.1f}s)")


def _record(args: argparse.Namespace, output: Path) -> None:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        _fail(
            "playwright is not installed. Run "
            '`python -m pip install -e ".[demo]"` and '
            "`python -m playwright install chromium`."
        )

    try:
        health = _read_json(urljoin(args.base_url, "/api/voix/health"))
    except (urllib.error.URLError, OSError, ValueError) as exc:
        _fail(
            f"web app is not reachable at {args.base_url}: {exc}. "
            "Start the API and web server first (see docs/DEMO.md)."
        )

    if not health.get("ready", False):
        print(
            "warning: the web health check is not ready; "
            f"status={health.get('status')!r}, warnings={health.get('warnings')!r}",
            file=sys.stderr,
        )

    image = args.image.expanduser().resolve()
    if not image.is_file():
        _fail(f"face image not found: {image}")

    output.parent.mkdir(parents=True, exist_ok=True)
    started = 0.0
    wait_start = 0.0
    wait_end = 0.0
    play_time = 0.0
    audio_path: Optional[Path] = None

    with tempfile.TemporaryDirectory(prefix="voix-web-demo-") as tmp_name:
        tmp = Path(tmp_name)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                headless=not args.headed,
                channel=args.browser_channel or None,
            )
            context = browser.new_context(
                viewport={"width": 1440, "height": 900},
                record_video_dir=str(tmp),
                record_video_size={"width": 1440, "height": 900},
            )
            page = context.new_page()
            started = time.monotonic()

            def mark() -> float:
                return time.monotonic() - started

            def pause(milliseconds: int) -> None:
                page.wait_for_timeout(milliseconds)

            page.goto(args.base_url, wait_until="networkidle")
            pause(1200)
            page.get_by_role("link", name="Open the Playground").first.click()
            page.get_by_text("Drop a face image").wait_for(timeout=60_000)
            pause(900)

            page.get_by_text("Drop a face image").scroll_into_view_if_needed()
            pause(500)
            page.locator('input[type="file"]').first.set_input_files(str(image))
            pause(1400)
            page.get_by_role("button", name="Continue to the line").click()
            pause(900)

            if args.text:
                script = page.locator("#script")
                script.click()
                script.fill(args.text)
                pause(700)

            page.get_by_role("button", name="Continue to voices").click()
            pause(900)

            cards = page.locator('button[aria-pressed]').filter(has_text="TAKE")
            if cards.count() != 3:
                _fail(f"expected 3 direction cards, found {cards.count()}")
            for index in range(cards.count()):
                cards.nth(index).scroll_into_view_if_needed()
                cards.nth(index).hover()
                pause(650)

            direction = DIRECTIONS[args.direction]
            page.get_by_role("button", name=re.compile(direction)).click()
            pause(700)
            page.locator("#consent").click()
            pause(600)

            generate = page.get_by_role("button", name=re.compile(r"Generate \d+ takes?"))
            generate.scroll_into_view_if_needed()
            pause(500)

            wait_start = mark()
            with page.expect_response(
                lambda response: (
                    response.request.method == "POST"
                    and response.url.endswith("/api/voix/jobs")
                ),
                timeout=60_000,
            ) as created_response:
                generate.click()
            pause(1600)

            created = created_response.value.json()
            job_id = created.get("job_id")
            if not job_id:
                _fail(f"job response did not include a job_id: {created}")

            page.wait_for_selector("#take-room", timeout=args.generation_timeout * 1000)
            wait_end = mark()
            pause(900)
            page.locator("#take-room").scroll_into_view_if_needed()
            pause(1200)

            play = page.locator('#take-room button[aria-label^="Play Take"]').first
            play.click()
            play_time = mark()
            pause(7600)

            try:
                download_url = urljoin(
                    args.base_url,
                    f"/api/voix/jobs/{job_id}/audio/1?download=1",
                )
                response = page.request.get(download_url, timeout=60_000)
                if response.ok:
                    audio_path = tmp / "candidate-1.wav"
                    audio_path.write_bytes(response.body())
                else:
                    print(
                        "warning: candidate download failed; recording silent video",
                        file=sys.stderr,
                    )
            except Exception as exc:  # noqa: BLE001 - video should still be usable
                print(f"warning: candidate download failed ({exc})", file=sys.stderr)

            pause(400)
            context.close()
            browser.close()

        videos = sorted(tmp.glob("*.webm"), key=lambda path: path.stat().st_size)
        if not videos:
            _fail("Playwright did not produce a video file")
        raw = videos[-1]
        _render_video(
            raw=raw,
            output=output,
            wait_start=wait_start,
            wait_end=wait_end,
            play_time=play_time,
            audio=audio_path,
            speedup=args.speedup,
            keep_webm=args.keep_webm,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Record a VOIX web demo video with Playwright and ffmpeg."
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
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output MP4 path (default: {DEFAULT_OUTPUT.relative_to(ROOT)}).",
    )
    parser.add_argument(
        "--direction",
        choices=sorted(DIRECTIONS),
        default="explore",
        help="Direction card to use (default: explore, three takes).",
    )
    parser.add_argument(
        "--text",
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
        "--speedup",
        type=float,
        default=12.0,
        help="Playback speed for the synthesis wait time-lapse (default: 12).",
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
        "--keep-webm",
        action="store_true",
        help="Keep the unedited WebM next to the MP4.",
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="Do not mux the first generated WAV into the video.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print a machine-readable result summary.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    output = args.output.expanduser()
    if not output.is_absolute():
        output = ROOT / output
    try:
        _record(args, output)
    except Exception as exc:  # noqa: BLE001 - keep the CLI error actionable
        _fail(str(exc))
    if args.json:
        print(
            json.dumps(
                {
                    "output": str(output),
                    "image": str(args.image),
                    "direction": args.direction,
                }
            )
        )
    else:
        print(f"done: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
