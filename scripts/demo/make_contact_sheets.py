"""Make timestamped contact sheets from the raw demo for cut selection.

    python scripts/demo/make_contact_sheets.py --video results/demo/raw/product_demo_raw.webm
    python scripts/demo/make_contact_sheets.py --start 10 --end 40 --fps 4

Each tile is labelled with the source timecode.  Sheets are written to
``results/demo/build/sheets``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VIDEO = ROOT / "results" / "demo" / "raw" / "product_demo_raw.webm"
DEFAULT_OUT = ROOT / "results" / "demo" / "build" / "sheets"

FILTER = (
    "fps={fps},scale={width}:-1,"
    "drawtext=fontfile='C\\:/Windows/Fonts/segoeuib.ttf':"
    "text='%{{pts\\:hms}}':x=8:y=8:fontsize=20:fontcolor=white:"
    "box=1:boxcolor=black@0.65:boxborderw=6,"
    "tile={cols}x{rows}"
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Timestamped contact sheets.")
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--rows", type=int, default=5)
    parser.add_argument("--start", type=float, default=None)
    parser.add_argument("--end", type=float, default=None)
    parser.add_argument("--prefix", default="sheet")
    args = parser.parse_args()

    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob(f"{args.prefix}-*.png"):
        stale.unlink()

    args_list = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error"]
    if args.start is not None:
        args_list += ["-ss", str(args.start)]
    if args.end is not None:
        args_list += ["-to", str(args.end)]
    args_list += ["-i", str(args.video)]
    args_list += [
        "-vf",
        FILTER.format(fps=args.fps, width=args.width, cols=args.cols, rows=args.rows),
        "-vsync",
        "0",
        str(out_dir / f"{args.prefix}-%02d.png"),
    ]
    import subprocess

    result = subprocess.run(args_list, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stderr[-3000:])
        raise SystemExit(1)

    sheets = sorted(out_dir.glob(f"{args.prefix}-*.png"))
    print(f"wrote {len(sheets)} sheets to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
