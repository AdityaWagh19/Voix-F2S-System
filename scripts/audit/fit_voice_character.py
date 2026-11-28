"""Fit the demo-only face-derived voice-character calibration.

The calibration is a deterministic statistical sketch, not a trained model:

1.  Read the frozen CFVN ``e_f_voice`` embeddings for VoxCeleb2 V2.
2.  Fit and remove the gender/age component on the train split.
3.  Take the first principal component of the train residual.
4.  Fix the sign deterministically (largest absolute loading positive).
5.  Set the pitch scale from the 90th percentile of absolute validation
    residuals.

The output is ``voix.voice_character.v1`` and is consumed only by the demo
harness.  It does not modify the canonical serving path.

Usage:
    python scripts/audit/fit_voice_character.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voix.inference.voice_character import (  # noqa: E402
    CALIBRATION_SCHEMA,
    EMBEDDING_DIM,
    METHOD,
    save_calibration,
    vector_sha256,
)
from voix.models.contrastive_net import ContrastiveFaceVoiceNet  # noqa: E402

DEFAULT_FEATURES = ROOT / "data" / "processed" / "voxceleb2_v2" / "features_v2.h5"
DEFAULT_CFVN = ROOT / "results" / "checkpoints" / "cfvn_v2_best.pt"
DEFAULT_SCALER = ROOT / "data" / "processed" / "voxceleb2_v2" / "face_scaler_v2.pt"
DEFAULT_OUTPUT = ROOT / "results" / "audit" / "voice_character" / "calibration.json"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_strings(dataset: Any) -> np.ndarray:
    return np.asarray(
        [
            value.decode("utf-8") if isinstance(value, bytes) else str(value)
            for value in dataset[:]
        ]
    )


def _fit_projection(
    embeddings: np.ndarray,
    gender: np.ndarray,
    age: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return PC1, the gender/age regression coefficients, and variance share."""
    design = np.column_stack(
        [np.ones(int(mask.sum())), gender[mask], age[mask]]
    )
    beta, _, _, _ = np.linalg.lstsq(design, embeddings[mask], rcond=None)
    residual = embeddings[mask] - design @ beta
    centered = residual - residual.mean(axis=0, keepdims=True)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    projection = vt[0]
    variance_share = float(singular[0] ** 2 / np.sum(singular**2))
    return projection, beta, variance_share


def _pc1(
    embeddings: np.ndarray,
    gender: np.ndarray,
    age: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    projection, _, _ = _fit_projection(embeddings, gender, age, mask)
    return projection


def _split_half_cosine(
    embeddings: np.ndarray,
    gender: np.ndarray,
    age: np.ndarray,
    mask: np.ndarray,
    seed: int,
    groups: Optional[np.ndarray] = None,
) -> float:
    """Absolute cosine between PC1 directions fitted on two disjoint halves."""
    rng = np.random.default_rng(seed)
    if groups is None:
        indices = np.flatnonzero(mask)
        rng.shuffle(indices)
        midpoint = len(indices) // 2
        first = np.zeros_like(mask, dtype=bool)
        second = np.zeros_like(mask, dtype=bool)
        first[indices[:midpoint]] = True
        second[indices[midpoint:]] = True
    else:
        unique = np.unique(groups[mask])
        rng.shuffle(unique)
        midpoint = len(unique) // 2
        first = mask & np.isin(groups, unique[:midpoint])
        second = mask & np.isin(groups, unique[midpoint:])
    first_projection = _pc1(embeddings, gender, age, first)
    second_projection = _pc1(embeddings, gender, age, second)
    return abs(float(first_projection @ second_projection))


def _load_embeddings(
    features_path: Path,
    cfvn_path: Path,
    device: str,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model = ContrastiveFaceVoiceNet.from_checkpoint(str(cfvn_path), device=device)
    with h5py.File(features_path, "r") as handle:
        face_features = handle["face_features"][:]
        gender = handle["face_gender"][:].astype(np.float64)
        age = handle["face_age"][:].reshape(-1).astype(np.float64)
        speaker_ids = _read_strings(handle["speaker_ids"])
        split = _read_strings(handle["split"])

    embeddings = np.zeros((len(face_features), EMBEDDING_DIM), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(face_features), batch_size):
            stop = min(start + batch_size, len(face_features))
            batch = torch.from_numpy(face_features[start:stop]).to(device)
            embeddings[start:stop] = (
                model(batch, normalize=True).detach().cpu().numpy()
            )
    embeddings = embeddings.astype(np.float64)
    embeddings /= np.maximum(
        np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12
    )
    return embeddings, gender, age, speaker_ids, split


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--cfvn", type=Path, default=DEFAULT_CFVN)
    parser.add_argument("--scaler", type=Path, default=DEFAULT_SCALER)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--pitch-bound", type=float, default=1.75)
    parser.add_argument("--pitch-temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    embeddings, gender, age, speaker_ids, split = _load_embeddings(
        args.features,
        args.cfvn,
        args.device,
        args.batch_size,
    )
    train = split == "train"
    val = split == "val"
    if not train.any() or not val.any():
        raise RuntimeError("features file must contain train and val splits")

    projection, beta, variance_share = _fit_projection(
        embeddings, gender, age, train
    )
    if projection[np.argmax(np.abs(projection))] < 0:
        projection = -projection
    residual_beta = beta @ projection

    train_design = np.column_stack([np.ones(int(train.sum())), gender[train], age[train]])
    train_residual = embeddings[train] @ projection - train_design @ residual_beta
    val_design = np.column_stack([np.ones(int(val.sum())), gender[val], age[val]])
    val_residual = embeddings[val] @ projection - val_design @ residual_beta
    residual_scale = float(np.percentile(np.abs(val_residual), 90))

    frame_split_half = _split_half_cosine(
        embeddings, gender, age, train, args.seed
    )
    speaker_split_half = _split_half_cosine(
        embeddings, gender, age, train, args.seed, groups=speaker_ids
    )

    calibration: Dict[str, Any] = {
        "schema_version": CALIBRATION_SCHEMA,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "level": "exploratory_demo",
        "method": METHOD,
        "embedding": "cfvn_e_f_voice",
        "embedding_dim": EMBEDDING_DIM,
        "projection": [float(value) for value in projection],
        "projection_sha256": vector_sha256(projection),
        "residual_beta": [float(value) for value in residual_beta],
        "residual_beta_sha256": vector_sha256(residual_beta),
        "residual_scale": residual_scale,
        "pitch_bound_semitones": float(args.pitch_bound),
        "pitch_temperature": float(args.pitch_temperature),
        "fit": {
            "dataset": "voxceleb2_v2",
            "split": "train",
            "n_train_rows": int(train.sum()),
            "n_train_speakers": int(len(np.unique(speaker_ids[train]))),
            "n_val_rows": int(val.sum()),
            "n_val_speakers": int(len(np.unique(speaker_ids[val]))),
            "residualization": ["intercept", "gender", "age"],
            "projection_source": (
                "first principal component of the gender/age-residualized "
                "CFVN e_f_voice embedding"
            ),
            "explained_variance_ratio_pc1": variance_share,
            "frame_split_half_pc1_cosine": frame_split_half,
            "speaker_split_half_pc1_cosine": speaker_split_half,
            "sign_convention": "largest absolute loading positive",
            "val_p90_abs_residual": residual_scale,
            "train_residual_mean": float(train_residual.mean()),
            "train_residual_std": float(train_residual.std()),
            "val_residual_mean": float(val_residual.mean()),
            "val_residual_std": float(val_residual.std()),
        },
        "hashes": {
            "cfvn_checkpoint": _sha256_file(args.cfvn),
            "face_scaler": _sha256_file(args.scaler),
            "features_h5": _sha256_file(args.features),
        },
        "claims": {
            "learned_identity": False,
            "human_validated": False,
            "heuristic_character_sketch": True,
        },
        "notes": [
            "Demo-only layer; it does not change the canonical face-to-voice path.",
            "The offset is a bounded sketch, not an identity reconstruction.",
            "Pace is disabled because a 3% time-stretch raised Whisper WER in the prototype.",
            "No human MOS/CMOS or identification study has validated this layer.",
        ],
    }
    output = save_calibration(args.output, calibration)
    print(f"wrote {output}")
    print(f"projection_sha256 {calibration['projection_sha256']}")
    print(f"residual_scale {residual_scale:.6f}")
    print(f"frame_split_half {frame_split_half:.4f}")
    print(f"speaker_split_half {speaker_split_half:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
