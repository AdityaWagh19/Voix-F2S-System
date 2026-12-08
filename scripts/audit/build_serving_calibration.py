"""Build the packaged serving copy of the style-manifold calibration.

The research artifact under ``results/audit/style_calibration`` is the source
of truth.  Serving needs a small, versioned copy inside the installed package
plus the per-gender p95 style-norm caps used by the runtime guard.  This
script verifies the calibration's provenance hash against the real-style bank,
computes the caps, and writes the packaged artifact.

Usage:
    python scripts/audit/build_serving_calibration.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CALIBRATION = ROOT / "results" / "audit" / "style_calibration" / "calibration.json"
DEFAULT_BANK = ROOT / "results" / "audit" / "style_calibration" / "real_style_bank.json"
DEFAULT_OUTPUT = ROOT / "voix" / "data" / "calibration" / "style_calibration_v1.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _norm_caps(bank: Dict[str, Any]) -> Dict[str, float]:
    grouped: Dict[str, list[float]] = {}
    for entry in bank["entries"]:
        gender = str(entry["gender"])
        vector = np.asarray(entry["style_vector"], dtype=np.float64).reshape(-1)
        if vector.size == 0 or not np.isfinite(vector).all():
            raise ValueError("style bank contains an empty or non-finite style")
        grouped.setdefault(gender, []).append(float(np.linalg.norm(vector)))
    missing = {"female", "male"} - set(grouped)
    if missing:
        raise ValueError(f"style bank is missing genders: {sorted(missing)}")
    return {
        gender: float(np.percentile(norms, 95))
        for gender, norms in grouped.items()
    }


def _repo_relative(value: Any) -> str:
    path = Path(str(value))
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def build(calibration_path: Path, bank_path: Path, output_path: Path) -> Dict[str, Any]:
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    bank = json.loads(bank_path.read_text(encoding="utf-8"))

    bank_sha = _sha256(bank_path)
    expected_bank_sha = (calibration.get("real_source") or {}).get("sha256")
    if expected_bank_sha and expected_bank_sha != bank_sha:
        raise ValueError(
            f"real-style bank hash mismatch: {bank_sha} != {expected_bank_sha}"
        )

    artifact = dict(calibration)
    # Replace build-machine absolute paths with repository-relative ones.
    for section, key in (("face_source", "report"), ("real_source", "bank")):
        source = artifact.get(section)
        if isinstance(source, dict) and source.get(key):
            source[key] = _repo_relative(source[key])
    artifact["norm_caps_p95"] = _norm_caps(bank)
    artifact["notes"] = [
        "Gender-matched mean translation: s' = s + alpha * (mean_real - mean_face).",
        "Within a gender, every pairwise difference is preserved exactly.",
        "Serving applies this translation plus the per-gender p95 norm guard.",
        "This is exploratory calibration, not a checkpoint change.",
        "Real styles come from AMI headset speech, not from a demo identity.",
    ]
    artifact["serving_artifact"] = {
        "schema_version": "voix.style_calibration.serving.v1",
        "source_calibration": calibration_path.relative_to(ROOT).as_posix(),
        "source_calibration_sha256": _sha256(calibration_path),
        "real_style_bank": bank_path.relative_to(ROOT).as_posix(),
        "real_style_bank_sha256": bank_sha,
        "notes": [
            "Packaged copy used by the serving pipeline.",
            "norm_caps_p95 is the per-gender p95 style norm from the real-style bank.",
        ],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(artifact, indent=2) + "\n", encoding="utf-8"
    )
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    artifact = build(args.calibration, args.bank, args.output)
    print(
        f"wrote {args.output} "
        f"(female cap {artifact['norm_caps_p95']['female']:.4f}, "
        f"male cap {artifact['norm_caps_p95']['male']:.4f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
