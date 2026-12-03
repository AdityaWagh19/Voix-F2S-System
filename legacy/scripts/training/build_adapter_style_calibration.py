#!/usr/bin/env python3
"""Fit the demo style calibration for a specific adapter checkpoint.

The canonical ``calibration.json`` stores a gender-matched mean translation
fitted to the canonical adapter's face-derived styles.  Applying that delta to
a different adapter leaves a residual mean offset, because the new adapter's
face styles occupy a different location.  This script recomputes the adapter's
styles from the cached upstream ``e_s`` vectors in the face-voice diversity
report, then fits the translation against the same real AMI style bank.

Only the frozen upstream ``e_s`` vectors are reused; the face images, CFVN,
CVAE, and real style bank are unchanged.  The output is an exploratory demo
calibration, not a serving path and not a checkpoint change.

Example:
    python scripts/training/build_adapter_style_calibration.py \
        --adapter checkpoints/experiments/style_adapter_residual_whiten_norm_v1.pt \
        --output results/audit/style_calibration/calibration_whiten_norm_v1.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voix.models.adapter import StyleAdapter  # noqa: E402
from voix.models.style_calibration import (  # noqa: E402
    GENDERS,
    fit_translation,
    save_calibration,
)

DEFAULT_FACE_REPORT = (
    ROOT / "results" / "audit" / "face_voice_diversity" / "face_voice_diversity.json"
)
DEFAULT_BANK = ROOT / "results" / "audit" / "style_calibration" / "real_style_bank.json"
DEFAULT_OUTPUT = (
    ROOT / "results" / "audit" / "style_calibration" / "calibration_adapter.json"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--face-report", type=Path, default=DEFAULT_FACE_REPORT)
    parser.add_argument("--real-bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument(
        "--exclude-faces",
        nargs="*",
        default=[],
        help=(
            "Face labels or ID prefixes to leave out of the fit, e.g. "
            "'C1_03_adult_female_Sandra_Bullock' or 'C1_03'. Use this to fit "
            "the calibration on disjoint faces for a clean held-out estimate."
        ),
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return parser.parse_args(argv)


def load_adapter(path: Path, device: str) -> tuple[StyleAdapter, Dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    hparams = checkpoint.get("hparams", {})
    model = StyleAdapter(
        in_dim=int(hparams.get("in_dim", 192)),
        hidden_dim=int(hparams.get("hidden_dim", 256)),
        out_dim=int(hparams.get("out_dim", 256)),
        dropout=float(hparams.get("dropout", 0.0)),
        whiten_input=bool(hparams.get("whiten_input", False)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, checkpoint


def _excluded_labels(
    labels: Sequence[str], tokens: Sequence[str]
) -> set[str]:
    """Resolve exclusion tokens (full label or ID prefix) against labels."""
    excluded: set[str] = set()
    unmatched: List[str] = []
    for token in tokens:
        matches = {
            label
            for label in labels
            if label == token or label.startswith(f"{token}_")
        }
        if not matches:
            unmatched.append(token)
        excluded |= matches
    if unmatched:
        raise ValueError(
            "exclusion tokens matched no face labels: " + ", ".join(unmatched)
        )
    return excluded


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    device = args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    if not args.adapter.exists():
        raise FileNotFoundError(args.adapter)

    face_report = json.loads(args.face_report.read_text(encoding="utf-8"))
    bank = json.loads(args.real_bank.read_text(encoding="utf-8"))
    adapter, checkpoint = load_adapter(args.adapter, device)

    labels: List[str] = []
    e_s_vectors: List[List[float]] = []
    face_by_gender: Dict[str, List[List[float]]] = {g: [] for g in GENDERS}
    all_labels = [str(entry.get("label")) for entry in face_report["entries"]]
    excluded_labels = _excluded_labels(all_labels, args.exclude_faces)
    with torch.no_grad():
        for entry in face_report["entries"]:
            label = str(entry.get("label"))
            if label in excluded_labels:
                continue
            vector = np.asarray(entry["e_s_vector"], dtype=np.float64).reshape(-1)
            if vector.shape != (192,):
                raise ValueError(
                    f"e_s for {entry.get('label')!r} has shape {vector.shape}"
                )
            style = adapter(
                torch.as_tensor(vector, dtype=torch.float32, device=device).unsqueeze(0)
            ).reshape(-1)
            if style.numel() != 256:
                raise ValueError(
                    f"adapter produced {style.numel()} values for "
                    f"{entry.get('label')!r}, expected 256"
                )
            gender = "female" if int(entry["gender"]) == 0 else "male"
            face_by_gender[gender].append(style.cpu().double().tolist())
            labels.append(label)
            e_s_vectors.append(vector.tolist())

    real_by_gender: Dict[str, List[List[float]]] = {g: [] for g in GENDERS}
    for entry in bank["entries"]:
        gender = str(entry["gender"])
        vector = np.asarray(entry["style_vector"], dtype=np.float64).reshape(-1)
        if vector.shape != (256,):
            raise ValueError(
                f"real style {entry.get('clip_id')!r} has shape {vector.shape}"
            )
        real_by_gender[gender].append(vector.tolist())

    for gender in GENDERS:
        if len(face_by_gender[gender]) < 2:
            raise RuntimeError(f"too few face styles for {gender}")
        if len(real_by_gender[gender]) < 2:
            raise RuntimeError(f"too few real styles for {gender}")

    calibration = fit_translation(
        face_by_gender,
        real_by_gender,
        alpha=float(args.alpha),
        face_source={
            "report": str(args.face_report),
            "sha256": _sha256(args.face_report),
            "adapter": str(args.adapter),
            "adapter_sha256": _sha256(args.adapter),
            "adapter_epoch": checkpoint.get("epoch"),
            "n": len(labels),
            "excluded_faces": sorted(excluded_labels),
            "n_excluded": len(excluded_labels),
            "description": (
                "cached e_s -> StyleAdapter styles for the adapter checkpoint"
            ),
        },
        real_source={
            "bank": str(args.real_bank),
            "sha256": _sha256(args.real_bank),
            "n": len(bank["entries"]),
            "description": "real AMI headset styles from the frozen StyleTTS2 encoder",
        },
        notes=[
            "Gender-matched mean translation: s' = s + alpha * (mean_real - mean_face).",
            "Fitted to this adapter's face-derived styles, not the canonical adapter's.",
            "Within a gender, every pairwise difference is preserved exactly.",
            "This is an exploratory demo calibration, not a serving path and not a checkpoint change.",
            "Real styles come from AMI headset speech, not from the demo identity.",
        ]
        + (
            [
                "Fit excludes the held-out faces listed in face_source.excluded_faces."
            ]
            if excluded_labels
            else []
        ),
    )
    save_calibration(args.output, calibration)

    summary = {
        gender: {
            "n_face": calibration["by_gender"][gender]["face"]["n"],
            "n_real": calibration["by_gender"][gender]["real"]["n"],
            "face_mean_norm": calibration["by_gender"][gender]["face_mean_norm"],
            "real_mean_norm": calibration["by_gender"][gender]["real_mean_norm"],
            "delta_norm": calibration["by_gender"][gender]["delta_norm"],
            "cos_face_mean_real_mean": calibration["by_gender"][gender][
                "cos_face_mean_real_mean"
            ],
        }
        for gender in GENDERS
    }
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Wrote {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
