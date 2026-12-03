"""One-command launcher for the face-derived character demo.

The launcher does three things:

1. Verify the canonical artifact manifest (required artifacts, SHA-256).
2. Invoke ``scripts/demo/generate_character_demo.py`` with the caller's args.
3. Re-verify the written report hash, calibration hashes, and every audio hash.

It does not change synthesis, selection, or evaluation.  The demo itself
remains the single source of generation behavior.

Usage:
    python scripts/demo/run_character_demo.py --faces face-a.jpg face-b.jpg
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "scripts" / "demo" / "generate_character_demo.py"
# A live default that does not overwrite the committed prototype report at
# results/demo/voice_character_v2/.  Pass --output-dir to choose another location.
DEFAULT_OUTPUT = ROOT / "results" / "demo" / "voice_character_run"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _preflight() -> dict[str, Any]:
    from voix.utils.artifacts import verify_artifacts

    report = verify_artifacts(verify_hash=True)
    if not report["ok"]:
        failed = ", ".join(report["failed_required"]) or "unknown"
        raise SystemExit(f"artifact preflight failed: {failed}")
    counts = report["counts"]
    print(
        f"preflight: {counts['required_ok']}/{counts['required']} required "
        f"artifacts verified",
        flush=True,
    )
    return report


def _verify_run(output_dir: Path) -> dict[str, Any]:
    """Verify the report hash, calibration hashes, and every audio hash."""
    report_path = output_dir / "report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"report not found: {report_path}")
    recorded = (output_dir / "report.sha256").read_text(encoding="utf-8").strip()
    actual = _sha256(report_path)
    if actual != recorded:
        raise ValueError(f"report hash mismatch: {actual} != {recorded}")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    design = report["design"]
    for key in ("character_calibration", "style_calibration", "style_bank"):
        entry = design.get(key)
        if not entry:
            continue
        path = Path(entry["path"])
        if not path.is_file():
            raise FileNotFoundError(f"{key} not found: {path}")
        digest = _sha256(path)
        if digest != entry["sha256"]:
            raise ValueError(f"{key} hash mismatch: {digest} != {entry['sha256']}")

    audio_count = 0
    for face in report["faces"]:
        for candidate in face["candidates"]:
            path = Path(candidate["wav_path"])
            if not path.is_file():
                raise FileNotFoundError(f"audio not found: {path}")
            digest = _sha256(path)
            if digest != candidate["audio_sha256"]:
                raise ValueError(f"audio hash mismatch: {path}")
            audio_count += 1
    if audio_count == 0:
        raise ValueError("report contains no audio candidates")
    return report


def _print_summary(report: Mapping[str, Any]) -> None:
    print(
        f"verified {len(report['faces'])} faces, "
        f"{sum(len(face['candidates']) for face in report['faces'])} audio files",
        flush=True,
    )
    for face in report["faces"]:
        character = face["character"]
        print(
            f"  {face['id']}: {face['gender_label']}, age {face['age']:.1f}, "
            f"pitch {character['pitch_semitones']:+.2f} st",
            flush=True,
        )


def parse_args(argv: Optional[Sequence[str]] = None) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--skip-preflight", action="store_true")
    known, rest = parser.parse_known_args(argv)
    return known, rest


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw or any(arg in ("-h", "--help") for arg in raw):
        return subprocess.call([sys.executable, str(DEMO), *raw])

    args, rest = parse_args(raw)
    if not args.skip_preflight:
        _preflight()

    command = [
        sys.executable,
        str(DEMO),
        *rest,
        "--output-dir",
        str(args.output_dir),
    ]
    if args.evaluate and "--evaluate" not in rest:
        command.append("--evaluate")
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        return int(completed.returncode)

    report = _verify_run(args.output_dir)
    _print_summary(report)
    print(f"report {args.output_dir / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
