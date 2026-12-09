"""Calibrate wall-clock marks against the recorded WebM.

Playwright's video timestamps can drift from ``time.monotonic()`` when the page
is heavy (WebGL, long scrolls).  The recorder saves a screenshot at every mark;
this script finds the frame that matches each screenshot and reports the video
time of every anchor.

    python scripts/demo/calibrate_anchors.py
    python scripts/demo/calibrate_anchors.py --raw results/demo/raw/product_demo_raw.webm
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW = ROOT / "results" / "demo" / "raw" / "product_demo_raw.webm"
DEFAULT_REPORT = ROOT / "results" / "demo" / "raw" / "report.json"
DEFAULT_OUT = ROOT / "results" / "demo" / "raw" / "anchors_calibrated.json"

THUMB = (128, 72)


def _thumb(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    small = cv2.resize(gray, THUMB, interpolation=cv2.INTER_AREA).astype(np.float32)
    small -= small.mean()
    small /= small.std() + 1e-6
    return small


def _similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float((a * b).mean())


def _load_anchor(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise SystemExit(f"could not read anchor: {path}")
    return _thumb(image)


def _coarse_scan(video: Path, anchors: Dict[str, np.ndarray]) -> Dict[str, float]:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise SystemExit(f"could not open video: {video}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    names = list(anchors)
    best: Dict[str, Tuple[float, int]] = {name: (-2.0, 0) for name in names}
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index % 5 == 0:  # ~5 fps at a 25 fps source
            thumb = _thumb(frame)
            for name in names:
                score = _similarity(thumb, anchors[name])
                if score > best[name][0]:
                    best[name] = (score, index)
        index += 1
    capture.release()
    return {name: best[name][1] / fps for name in names}


def _fine_scan(video: Path, anchor: np.ndarray, around: float, fps: float) -> Tuple[float, float]:
    capture = cv2.VideoCapture(str(video))
    start_frame = max(0, int((around - 0.6) * fps))
    end_frame = int((around + 0.6) * fps)
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    best_score, best_time = -2.0, around
    for frame_index in range(start_frame, end_frame + 1):
        ok, frame = capture.read()
        if not ok:
            break
        score = _similarity(_thumb(frame), anchor)
        if score > best_score:
            best_score, best_time = score, frame_index / fps
    capture.release()
    return best_time, best_score


def main() -> int:
    parser = argparse.ArgumentParser(description="Align mark screenshots with video frames.")
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    report = json.loads(args.report.read_text(encoding="utf-8"))
    anchors_dir = Path(report.get("anchors_dir") or args.report.parent / "anchors")
    marks: Dict[str, float] = report.get("marks", {})
    if not marks:
        raise SystemExit("report.json has no marks")

    anchors: Dict[str, np.ndarray] = {}
    for name in marks:
        path = anchors_dir / f"{name}.png"
        if path.is_file():
            anchors[name] = _load_anchor(path)
        else:
            print(f"warning: missing anchor for {name}")

    if not anchors:
        raise SystemExit("no anchor screenshots found")

    capture = cv2.VideoCapture(str(args.raw))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    capture.release()

    print(f"coarse scan: {len(anchors)} anchors, {args.raw.name}")
    coarse = _coarse_scan(args.raw, anchors)

    results: Dict[str, Dict[str, float]] = {}
    for name, anchor in anchors.items():
        video_time, score = _fine_scan(args.raw, anchor, coarse[name], fps)
        wall = marks[name]
        results[name] = {
            "wall_s": round(wall, 3),
            "video_s": round(video_time, 3),
            "offset_s": round(video_time - wall, 3),
            "score": round(score, 4),
        }
        print(
            f"  {name:<22} wall {wall:8.3f}  video {video_time:8.3f}"
            f"  offset {video_time - wall:+7.3f}  score {score:.3f}"
        )

    ordered = sorted(results.items(), key=lambda item: item[1]["video_s"])
    drift = [item[1]["offset_s"] for item in ordered]
    print(f"offset range: {min(drift):+.2f}s .. {max(drift):+.2f}s")

    payload = {
        "raw": str(args.raw),
        "fps": fps,
        "anchors": results,
        "order": [name for name, _ in ordered],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
