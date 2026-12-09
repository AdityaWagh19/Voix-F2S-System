"""Build the 60-second VOIX demo from the raw capture.

Steps:

1. Read cut points from ``cut.json`` (preferred), then calibrated anchors from
   ``anchors_calibrated.json``, then the capture marks in ``report.json``.
2. Cut and retime each scene to its target duration.
3. Concatenate the scenes and the closing card.
4. Place the ElevenLabs voiceover and the three real takes on the timeline.
5. Normalize the mix and mux the final 1920x1080 / 30 fps MP4.

    python scripts/demo/build_product_demo.py
    python scripts/demo/build_product_demo.py --no-captions --preview
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "results" / "demo" / "raw" / "product_demo_raw.webm"
REPORT = ROOT / "results" / "demo" / "raw" / "report.json"
CALIBRATED = ROOT / "results" / "demo" / "raw" / "anchors_calibrated.json"
VO_DIR = ROOT / "results" / "demo" / "voiceover"
END_CARD = ROOT / "results" / "demo" / "build" / "end_card.png"
BUILD = ROOT / "results" / "demo" / "build"
OUT = ROOT / "results" / "demo" / "voix_demo_60s.mp4"

FONT_BOLD = "C\\:/Windows/Fonts/seguisb.ttf"
FONT_REGULAR = "C\\:/Windows/Fonts/segoeui.ttf"


@dataclass
class Segment:
    name: str
    start: Optional[str]
    start_offset: float
    end: Optional[str]
    end_offset: float
    target: float
    fade: Optional[str] = None


# 10.0 overview / 5.2 licenses / 39.8 playground / 5.0 closing
SEGMENTS: List[Segment] = [
    Segment("s01_hero", "overview_loaded", -0.4, "face_field", 0.0, 5.2, "in"),
    Segment("s02_field", "face_field", 0.0, "waveform_hover", 0.0, 3.2),
    Segment("s03_to_licenses", "waveform_hover", 0.0, "licenses_loaded", 0.0, 1.6),
    Segment("s04_licenses", "licenses_loaded", 0.0, "playground_loaded", 0.0, 5.2),
    Segment("s05_playground", "playground_loaded", 0.0, "image_selected", 0.0, 1.8),
    Segment("s06_meta", "image_selected", 0.0, "face_metadata", 0.0, 2.6),
    Segment("s07_hold", "face_metadata", 0.0, "line_step", 0.0, 2.2),
    Segment("s08_line", "line_step", 0.0, "voices_step", 0.0, 2.6),
    Segment("s09_dirs", "voices_step", 0.0, "consent_ticked", 0.0, 3.6),
    Segment("s10_consent", "consent_ticked", 0.0, "generate_click", 0.0, 1.6),
    Segment("s11_wait", "generate_click", 0.0, "take_room", 0.0, 3.4),
    Segment("s12_reveal", "take_room", 0.0, "take_room_visible", 0.0, 1.8),
    Segment("s13_hold", "take_room_visible", 0.0, "sample_01", 0.0, 1.6),
    Segment("s14_take1", "sample_01", 0.0, "sample_02", 0.0, 4.8),
    Segment("s15_take2", "sample_02", 0.0, "sample_03", 0.0, 4.8),
    Segment("s16_take3", "sample_03", 0.0, "end", 0.0, 9.0, "out"),
]

CARD_SECONDS = 5.0

# Absolute placement on the 60 s master.
VOICE_CUES: List[Tuple[str, float]] = [
    ("01_overview", 0.70),
    ("02_licenses", 10.15),
    ("03a_photo", 15.55),
    ("03b_line", 22.00),
    ("03c_direction", 24.60),
    ("04_run_wait", 29.80),
    ("05_result", 33.10),
    ("06_take_one", 35.50),
    ("07_take_two", 40.20),
    ("08_take_three", 44.95),
    ("09_playground_outro", 49.60),
    ("10_closing", 55.60),
]

TAKE_CUES: List[Tuple[int, float]] = [
    (1, 36.4),
    (2, 41.2),
    (3, 46.0),
]
TAKE_EXCERPT = 3.5

# (text, start, end, y)
CAPTIONS: List[Tuple[str, float, float, str]] = [
    ("One photo \u2192 a field of synthetic voices", 5.0, 8.8, "bottom"),
    ("MIT code \u00b7 research-only weights \u00b7 synthetic output", 10.7, 14.4, "bottom"),
    ("Local image check \u00b7 1215 \u00d7 1215 px \u00b7 205 KB", 17.7, 20.9, "bottom"),
    ("Synthesis time-lapse \u00b7 real run takes minutes", 29.9, 32.8, "top"),
    ("WAV \u00b7 24 kHz \u00b7 synthetic", 51.4, 53.9, "bottom"),
]


def _ffmpeg() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


def _run(args: List[str], *, quiet: bool = True) -> None:
    result = subprocess.run(
        args,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        print("command failed:", " ".join(args), file=sys.stderr)
        print(result.stderr[-4000:], file=sys.stderr)
        raise SystemExit(1)
    if not quiet and result.stderr:
        print(result.stderr[-2000:])


def _mean_volume(path: Path) -> Optional[float]:
    result = subprocess.run(
        [_ffmpeg(), "-hide_banner", "-i", str(path), "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    match = re.search(r"mean_volume:\s*(-?[0-9.]+) dB", result.stderr)
    return float(match.group(1)) if match else None


def _integrated_loudness(path: Path) -> Optional[float]:
    result = subprocess.run(
        [
            _ffmpeg(),
            "-hide_banner",
            "-i",
            str(path),
            "-af",
            "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    match = re.search(r'"input_i"\s*:\s*"(-?[0-9.]+)"', result.stderr)
    return float(match.group(1)) if match else None


def _timeline() -> Tuple[List[Tuple[Segment, float, float, float]], Dict[str, float]]:
    cut_path = RAW.parent / "cut.json"
    cuts: Dict[str, Dict] = {}
    if cut_path.is_file():
        data = json.loads(cut_path.read_text(encoding="utf-8"))
        cuts = {item["name"]: item for item in data.get("segments", [])}

    calibration: Dict[str, Dict] = {}
    if CALIBRATED.is_file():
        calibration = json.loads(CALIBRATED.read_text(encoding="utf-8")).get("anchors", {})
    marks: Dict[str, float] = {}
    if REPORT.is_file():
        marks = json.loads(REPORT.read_text(encoding="utf-8")).get("marks", {})

    rows: List[Tuple[Segment, float, float, float, float]] = []
    cursor = 0.0
    starts: Dict[str, float] = {}
    for segment in SEGMENTS:
        override = cuts.get(segment.name, {})
        target = float(override.get("target", segment.target))
        if "in" in override and "out" in override:
            raw_start = float(override["in"])
            raw_end = float(override["out"])
            source = "cut"
        else:
            if segment.start is None or segment.end is None:
                continue
            pool = calibration or {name: {"video_s": value} for name, value in marks.items()}
            if segment.start not in pool or segment.end not in pool:
                raise SystemExit(
                    f"missing cut or mark for {segment.name}: "
                    f"{segment.start} / {segment.end}"
                )
            raw_start = pool[segment.start]["video_s"] + segment.start_offset
            raw_end = pool[segment.end]["video_s"] + segment.end_offset
            source = "cal" if calibration else "mark"
        if raw_end <= raw_start:
            raise SystemExit(f"{segment.name}: end before start ({raw_start} -> {raw_end})")
        rows.append((segment, raw_start, raw_end, cursor, target))
        starts[segment.name] = cursor
        cursor += target
    total = cursor + CARD_SECONDS
    print(f"\nvideo timeline: {total:.2f}s")
    for segment, raw_start, raw_end, start, target in rows:
        raw = raw_end - raw_start
        speed = raw / target
        print(
            f"  {segment.name:<16} {start:6.2f}-{start + target:6.2f}"
            f"  raw {raw_start:7.2f}-{raw_end:7.2f} ({raw:5.2f}s)  {speed:5.2f}x"
        )
    print(f"  {'card':<16} {cursor:6.2f}-{cursor + CARD_SECONDS:6.2f}")
    if abs(total - 60.0) > 0.05:
        raise SystemExit(f"timeline is {total:.2f}s, expected 60.0s")
    return rows, starts


def _render_segments(
    rows: List[Tuple[Segment, float, float, float, float]], preview: bool
) -> List[Path]:
    ffmpeg = _ffmpeg()
    segments_dir = BUILD / "segments"
    if segments_dir.exists():
        shutil.rmtree(segments_dir)
    segments_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    crf = "20" if preview else "15"
    preset = "veryfast" if preview else "medium"

    for segment, raw_start, raw_end, _, target in rows:
        speed = (raw_end - raw_start) / target
        filters = [
            f"setpts=(PTS-STARTPTS)/{speed:.6f}",
            "fps=30",
            "scale=1920:1080:flags=lanczos",
        ]
        if segment.fade == "in":
            filters.append("fade=t=in:st=0:d=0.5:color=white")
        if segment.fade == "out":
            filters.append(
                f"fade=t=out:st={target - 0.35:.3f}:d=0.35:color=white"
            )
        filters.append("format=yuv420p")

        path = segments_dir / f"{segment.name}.mp4"
        _run(
            [
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-ss", f"{raw_start:.3f}", "-to", f"{raw_end:.3f}",
                "-i", str(RAW),
                "-an",
                "-vf", ",".join(filters),
                "-t", f"{target:.3f}",
                "-r", "30",
                "-c:v", "libx264", "-preset", preset, "-crf", crf,
                "-pix_fmt", "yuv420p",
                str(path),
            ]
        )
        paths.append(path)
        print(f"  rendered {segment.name} ({target:.2f}s)")

    card_path = segments_dir / "s17_card.mp4"
    _run(
        [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-loop", "1", "-framerate", "30", "-i", str(END_CARD),
            "-vf",
            "scale=1920:1080,fade=t=in:st=0:d=0.5:color=white,format=yuv420p",
            "-t", f"{CARD_SECONDS:.3f}",
            "-r", "30",
            "-c:v", "libx264", "-preset", preset, "-crf", crf,
            "-pix_fmt", "yuv420p",
            str(card_path),
        ]
    )
    paths.append(card_path)
    print("  rendered s17_card (5.00s)")
    return paths


def _concat(paths: List[Path]) -> Path:
    list_path = BUILD / "segments.txt"
    lines = [f"file '{path.as_posix()}'" for path in paths]
    list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    output = BUILD / "video_silent.mp4"
    _run(
        [
            _ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(list_path),
            "-c", "copy", "-movflags", "+faststart",
            str(output),
        ]
    )
    return output


def _drawtext(text: str, start: float, end: float, position: str) -> str:
    font = FONT_BOLD
    escaped = text.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    escaped = escaped.replace("%", "\\%")
    if position == "top":
        x, y = "(w-text_w)/2", "104"
    else:
        x, y = "(w-text_w)/2", "h-112"
    return (
        f"drawtext=fontfile='{font}':text='{escaped}':x={x}:y={y}:"
        f"fontsize=30:fontcolor=0x323232:box=1:boxcolor=0xFFFFFF@0.92:"
        f"boxborderw=16:enable='between(t,{start:.2f},{end:.2f})'"
    )


def _add_captions(video: Path) -> Path:
    output = BUILD / "video_captions.mp4"
    script_path = BUILD / "captions.txt"
    chain = ",".join(_drawtext(*caption) for caption in CAPTIONS)
    script_path.write_text(
        f"[0:v]{chain},format=yuv420p[vout]\n", encoding="utf-8"
    )
    _run(
        [
            _ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(video),
            "-filter_complex_script", str(script_path),
            "-map", "[vout]",
            "-c:v", "libx264", "-preset", "medium", "-crf", "16",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(output),
        ]
    )
    return output


def _build_audio(report: Dict, preview: bool) -> Path:
    ffmpeg = _ffmpeg()
    inputs: List[str] = []
    filters: List[str] = []
    labels: List[str] = []

    for index, (clip_id, start) in enumerate(VOICE_CUES):
        path = VO_DIR / f"{clip_id}.mp3"
        if not path.is_file():
            raise SystemExit(f"missing voiceover clip: {path}")
        mean = _mean_volume(path)
        gain = 0.0 if mean is None else -19.5 - mean
        gain = max(-12.0, min(12.0, gain))
        inputs.append(str(path))
        filters.append(
            f"[{index}:a]aresample=48000,"
            "aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"volume={gain:.2f}dB,adelay={int(round(start * 1000))}|"
            f"{int(round(start * 1000))}[vo{index}]"
        )
        labels.append(f"[vo{index}]")

    take_paths = {int(item["index"]): Path(item["path"]) for item in report.get("takes", [])}
    offset = len(inputs)
    for take_index, start in TAKE_CUES:
        path = take_paths.get(take_index)
        if path is None or not path.is_file():
            raise SystemExit(f"missing take {take_index}")
        mean = _mean_volume(path)
        gain = 0.0 if mean is None else -20.5 - mean
        gain = max(-12.0, min(12.0, gain))
        inputs.append(str(path))
        filters.append(
            f"[{offset}:a]aresample=48000,"
            "aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"atrim=0:{TAKE_EXCERPT:.3f},asetpts=PTS-STARTPTS,"
            "afade=t=in:st=0:d=0.06,"
            f"afade=t=out:st={TAKE_EXCERPT - 0.22:.3f}:d=0.22,"
            f"volume={gain:.2f}dB,adelay={int(round(start * 1000))}|"
            f"{int(round(start * 1000))}[take{take_index}]"
        )
        labels.append(f"[take{take_index}]")
        offset += 1

    mix = BUILD / "mix.wav"
    script_path = BUILD / "audio_filter.txt"
    script_path.write_text(
        ";\n".join(filters)
        + f";\n{''.join(labels)}amix=inputs={len(labels)}:normalize=0:"
        "duration=longest:dropout_transition=0,"
        "apad=whole_dur=60,atrim=0:60[aout]\n",
        encoding="utf-8",
    )
    args = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
    for path in inputs:
        args += ["-i", path]
    args += [
        "-filter_complex_script", str(script_path),
        "-map", "[aout]",
        "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2",
        str(mix),
    ]
    _run(args)

    loudness = _integrated_loudness(mix)
    print(f"  mix loudness {loudness} LUFS -> loudnorm -16 LUFS / -2 dBTP")
    master = BUILD / "audio_master.wav"
    _run(
        [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(mix),
            "-af", "loudnorm=I=-16:TP=-2:LRA=11",
            "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2",
            str(master),
        ]
    )
    return master


def _mux(video: Path, audio: Path, out: Path, preview: bool) -> None:
    _run(
        [
            _ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(video), "-i", str(audio),
            "-map", "0:v", "-map", "1:a",
            "-c:v", "copy", "-c:a", "aac",
            "-b:a", "128k" if preview else "192k",
            "-ar", "48000",
            # Pin the container to the master length instead of letting a
            # one-frame stream mismatch shave time off the end.
            "-t", "60.0", "-movflags", "+faststart",
            str(out),
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the 60-second VOIX demo.")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--no-captions", action="store_true")
    parser.add_argument("--preview", action="store_true", help="Faster, lower bitrate render.")
    args = parser.parse_args()

    for path in (RAW, REPORT, END_CARD):
        if not path.is_file():
            raise SystemExit(f"missing input: {path}")

    report = json.loads(REPORT.read_text(encoding="utf-8"))
    BUILD.mkdir(parents=True, exist_ok=True)

    print("timeline")
    rows, _ = _timeline()
    print("\nvideo")
    paths = _render_segments(rows, args.preview)
    silent = _concat(paths)
    video = silent if args.no_captions else _add_captions(silent)

    print("\naudio")
    audio = _build_audio(report, args.preview)

    out = args.out if args.out.is_absolute() else ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    print("\nmux")
    _mux(video, audio, out, args.preview)
    print(f"wrote {out} ({out.stat().st_size / 1_000_000:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
