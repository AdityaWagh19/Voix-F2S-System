#!/usr/bin/env python3
"""Synthesize neutral face-derived voices for one adapter and run the ECAPA gate.

This is an exploratory candidate screen, not the canonical demo generator.  It
uses the same frozen CFVN -> CVAE -> StyleAdapter path, the same style
calibration, text, seed, and diffusion settings as the v3 neutral clips, but
loads a candidate adapter checkpoint and writes to a separate directory.

The gate is the pre-declared one from the v3 identity check: every neutral
pairwise ECAPA cosine must be at or below the maximum real same-gender
between-speaker cosine in ``ecapa_reference.json``.  This is a
speaker-embedding proxy, not a perceptual study.

Example:
    python scripts/demo/synthesize_identity_candidate.py \
        --adapter checkpoints/experiments/style_adapter_residual_whiten_v1.pt \
        --output-dir results/demo/identity_candidate_whiten_v1
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts" / "demo") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "demo"))

from generate_research_demo import (  # noqa: E402
    _ecapa_embedding,
    _face_style,
    _save,
    _synthesize,
)
from voix.models.style_calibration import (  # noqa: E402
    apply_translation,
    load_calibration,
    validate_calibration,
)

DEFAULT_FACES = [
    "C2_12_black_female_Lupita_Nyongo",
    "C1_02_young_male_Timothee_Chalamet",
    "C2_09_east_asian_male_Jackie_Chan",
]
DEFAULT_TEXT = "The human voice carries identity, emotion, and the rhythm of lived experience."
DEFAULT_FACE_REPORT = (
    ROOT / "results" / "audit" / "face_voice_diversity" / "face_voice_diversity.json"
)
DEFAULT_CALIBRATION = ROOT / "results" / "audit" / "style_calibration" / "calibration.json"
DEFAULT_ECAPA_REFERENCE = ROOT / "results" / "audit" / "ecapa_reference" / "ecapa_reference.json"


def _pairwise(vectors: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
    ids = list(vectors)
    rows = []
    for index, a in enumerate(ids):
        for b in ids[index + 1:]:
            rows.append(
                {
                    "a": a,
                    "b": b,
                    "cosine": float(np.dot(vectors[a], vectors[b])),
                }
            )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--faces", nargs="+", default=DEFAULT_FACES)
    parser.add_argument("--face-report", type=Path, default=DEFAULT_FACE_REPORT)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--calibration-alpha", type=float, default=1.0)
    parser.add_argument(
        "--calibration-alpha-timbre",
        type=float,
        default=None,
        help="Override the translation strength for the first 128 style dims.",
    )
    parser.add_argument(
        "--calibration-alpha-prosody",
        type=float,
        default=None,
        help="Override the translation strength for the last 128 style dims.",
    )
    parser.add_argument(
        "--calibration-deviation-gain",
        type=float,
        default=1.0,
        help=(
            "Scale each style's deviation from the gender-matched face mean "
            "before translation. 1.0 is the original mean-only calibration."
        ),
    )
    parser.add_argument("--ecapa-reference", type=Path, default=DEFAULT_ECAPA_REFERENCE)
    parser.add_argument("--text", default=DEFAULT_TEXT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--diffusion-steps", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=0.18)
    parser.add_argument("--beta", type=float, default=0.22)
    parser.add_argument("--loudness-lufs", type=float, default=-23.0)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = args.output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    face_report = json.loads(args.face_report.read_text(encoding="utf-8"))
    entries = {entry["label"]: entry for entry in face_report["entries"]}
    missing = [label for label in args.faces if label not in entries]
    if missing:
        raise KeyError(f"faces missing from report: {missing}")

    calibration = load_calibration(args.calibration)
    validate_calibration(calibration)

    from voix.inference.pipeline import VoixPipeline

    pipeline = VoixPipeline(
        adapter_checkpoint=str(args.adapter),
        device=device,
        enable_watermarking=False,
        tts_use_neural=True,
        tts_allow_fallback=False,
    )
    print(f"[candidate] adapter={args.adapter} device={device}", flush=True)
    print(f"[candidate] sample_rate={pipeline.tts.sample_rate}", flush=True)

    rows: List[Dict[str, Any]] = []
    for label in args.faces:
        entry = entries[label]
        face_path = Path(str(entry["face"]))
        if not face_path.is_file():
            raise FileNotFoundError(face_path)
        voice_id = "_".join(label.split("_")[:2])
        gender_key = "female" if int(entry["gender"]) == 0 else "male"
        print(f"[candidate] deriving style for {voice_id}", flush=True)
        style, gender, age = _face_style(pipeline, face_path)
        calibrated = apply_translation(
            style,
            calibration,
            gender_key,
            alpha=float(args.calibration_alpha),
            timbre_alpha=args.calibration_alpha_timbre,
            prosody_alpha=args.calibration_alpha_prosody,
            deviation_gain=args.calibration_deviation_gain,
        )
        destination = audio_dir / f"{voice_id}__neutral.wav"
        print(f"[candidate] synthesizing {destination.name}", flush=True)
        waveform = _synthesize(
            pipeline.tts,
            text=args.text,
            style=calibrated,
            gender=int(gender),
            age=float(age),
            seed=args.seed,
            diffusion_steps=args.diffusion_steps,
            alpha=args.alpha,
            beta=args.beta,
            f0_scale=1.0,
            loudness_lufs=args.loudness_lufs,
        )
        duration = _save(destination, waveform, int(pipeline.tts.sample_rate))
        rows.append(
            {
                "voice_id": voice_id,
                "label": label,
                "face": str(face_path),
                "wav_path": str(destination),
                "duration_s": float(duration),
                "style_norm": float(calibrated.norm()),
                "calibration_alpha": float(args.calibration_alpha),
                "calibration_alpha_timbre": args.calibration_alpha_timbre,
                "calibration_alpha_prosody": args.calibration_alpha_prosody,
                "calibration_deviation_gain": float(
                    args.calibration_deviation_gain
                ),
            }
        )

    from speechbrain.inference.speaker import EncoderClassifier

    ecapa_dir = ROOT / "checkpoints" / "speechbrain" / "spkrec-ecapa"
    ecapa = EncoderClassifier.from_hparams(
        source=str(ecapa_dir),
        savedir=str(ecapa_dir),
        run_opts={"device": device},
    )
    vectors = {
        row["voice_id"]: _ecapa_embedding(
            ecapa, Path(row["wav_path"]), int(pipeline.tts.sample_rate)
        )
        for row in rows
    }
    pairs = _pairwise(vectors)
    reference = json.loads(args.ecapa_reference.read_text(encoding="utf-8"))
    between = reference["between_speaker_same_gender"]
    max_pair = max(pair["cosine"] for pair in pairs)
    passed = max_pair <= float(between["max"])
    for row in rows:
        row["ecapa_vector"] = vectors[row["voice_id"]].tolist()

    report = {
        "schema_version": "voix.identity_candidate_screen.v1",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "level": "exploratory",
        "adapter": str(args.adapter),
        "design": {
            "faces": args.faces,
            "text": args.text,
            "seed": args.seed,
            "diffusion_steps": args.diffusion_steps,
            "alpha": args.alpha,
            "beta": args.beta,
            "calibration_alpha": args.calibration_alpha,
            "calibration_alpha_timbre": args.calibration_alpha_timbre,
            "calibration_alpha_prosody": args.calibration_alpha_prosody,
            "calibration_deviation_gain": float(
                args.calibration_deviation_gain
            ),
        },
        "clips": rows,
        "identity": {
            "metric": "speechbrain ECAPA cosine on 16 kHz neutral clips",
            "pairs": pairs,
            "max_pair_cosine": float(max_pair),
            "real_same_gender_reference": between,
            "criterion": "max neutral pair cosine <= real same-gender maximum",
            "passed": bool(passed),
        },
        "limitations": [
            "Exploratory candidate screen; it does not promote the adapter to canonical serving.",
            "ECAPA is a speaker-embedding proxy, not a perceptual or MOS result.",
            "The three demo faces are not a speaker-generalization benchmark.",
        ],
    }
    output_path = args.output_dir / "report.json"
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["identity"], indent=2), flush=True)
    print(f"Wrote {output_path}", flush=True)


if __name__ == "__main__":
    main()
