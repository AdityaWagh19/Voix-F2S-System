"""Deterministic face-derived voice-character sketch.

This module is a demo-only layer.  It does not modify, retrain, or replace the
canonical face -> CFVN -> CVAE -> StyleAdapter path.  It reads the frozen CFVN
``e_f_voice`` embedding, removes the gender/age component with coefficients
fitted on the VoxCeleb2 train split, and projects the residual onto a fixed
calibration direction.  The resulting scalar is mapped through ``tanh`` to a
bounded pitch offset.

The layer is deliberately labelled a *sketch*: it is face-conditioned and
repeatable, but it is not a learned perceptual identity mapping and it has not
been validated by a human listening study.

Schema: ``voix.voice_character.v1``.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

CALIBRATION_SCHEMA = "voix.voice_character.v1"
EMBEDDING_DIM = 192
METHOD = "residualized_cfvn_identity_projection"
MAX_PITCH_BOUND_SEMITONES = 6.0


@dataclass(frozen=True)
class VoiceCharacter:
    """Bounded face-derived pitch character for one face."""

    pitch_semitones: float
    pitch_scale: float
    raw_projection: float
    residual: float
    z: float
    gender: int
    age: float
    calibration_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "pitch_semitones": float(self.pitch_semitones),
            "pitch_scale": float(self.pitch_scale),
            "raw_projection": float(self.raw_projection),
            "residual": float(self.residual),
            "z": float(self.z),
            "gender": int(self.gender),
            "age": float(self.age),
            "calibration_sha256": self.calibration_sha256,
        }


def vector_sha256(vector: Any) -> str:
    """Deterministic hash for a float calibration vector."""
    array = np.asarray(vector, dtype=np.float32).reshape(-1).round(8)
    return hashlib.sha256(array.tobytes()).hexdigest()


def file_sha256(path: Any) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_calibration(calibration: Mapping[str, Any]) -> None:
    """Raise ``ValueError`` when a calibration artifact is unusable."""
    if calibration.get("schema_version") != CALIBRATION_SCHEMA:
        raise ValueError(
            f"unexpected voice-character schema "
            f"{calibration.get('schema_version')!r}"
        )
    if calibration.get("method") != METHOD:
        raise ValueError(
            f"unexpected voice-character method {calibration.get('method')!r}"
        )
    if int(calibration.get("embedding_dim", -1)) != EMBEDDING_DIM:
        raise ValueError(
            f"voice-character embedding_dim must be {EMBEDDING_DIM}, "
            f"got {calibration.get('embedding_dim')!r}"
        )
    projection = np.asarray(calibration.get("projection"), dtype=np.float64).reshape(-1)
    if projection.shape != (EMBEDDING_DIM,):
        raise ValueError(
            f"voice-character projection must have shape ({EMBEDDING_DIM},), "
            f"got {projection.shape}"
        )
    if not np.isfinite(projection).all():
        raise ValueError("voice-character projection contains non-finite values")
    norm = float(np.linalg.norm(projection))
    if not math.isclose(norm, 1.0, rel_tol=1e-5, abs_tol=1e-5):
        raise ValueError(f"voice-character projection must be unit-norm, got {norm}")
    beta = np.asarray(calibration.get("residual_beta"), dtype=np.float64).reshape(-1)
    if beta.shape != (3,):
        raise ValueError(
            f"voice-character residual_beta must have shape (3,), got {beta.shape}"
        )
    if not np.isfinite(beta).all():
        raise ValueError("voice-character residual_beta contains non-finite values")
    scale = float(calibration.get("residual_scale", 0.0))
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(
            f"voice-character residual_scale must be finite and > 0, got {scale!r}"
        )
    bound = float(calibration.get("pitch_bound_semitones", 0.0))
    if not math.isfinite(bound) or not 0.0 < bound <= MAX_PITCH_BOUND_SEMITONES:
        raise ValueError(
            "voice-character pitch_bound_semitones must be in "
            f"(0, {MAX_PITCH_BOUND_SEMITONES}], got {bound!r}"
        )
    temperature = float(calibration.get("pitch_temperature", 0.0))
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(
            "voice-character pitch_temperature must be finite and > 0, "
            f"got {temperature!r}"
        )


def load_calibration(path: Any) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_calibration(payload)
    return payload


def save_calibration(path: Any, calibration: Mapping[str, Any]) -> Path:
    validate_calibration(calibration)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(calibration, indent=2) + "\n", encoding="utf-8")
    return target


def character_from_embedding(
    e_f_voice: Any,
    gender: int,
    age: float,
    calibration: Mapping[str, Any],
    *,
    calibration_sha256: Optional[str] = None,
) -> VoiceCharacter:
    """Return the bounded pitch character for one CFVN voice embedding.

    Args:
        e_f_voice: Frozen CFVN output, shape ``(192,)`` or ``(1, 192)``.  The
            vector is L2-normalised defensively so a caller cannot change the
            character by passing an unnormalised copy of the same embedding.
        gender: Pipeline convention, ``0`` = female, ``1`` = male.
        age: Face-estimated age in years.
        calibration: Validated ``voix.voice_character.v1`` artifact.
        calibration_sha256: Optional precomputed artifact hash for provenance.

    Returns:
        ``VoiceCharacter`` with a bounded pitch offset and multiplicative
        ``pitch_scale`` suitable for the StyleTTS2 backend.
    """
    validate_calibration(calibration)
    embedding = np.asarray(e_f_voice, dtype=np.float64).reshape(-1)
    if embedding.shape != (EMBEDDING_DIM,):
        raise ValueError(
            f"e_f_voice must have shape ({EMBEDDING_DIM},), got {embedding.shape}"
        )
    if not np.isfinite(embedding).all():
        raise ValueError("e_f_voice contains non-finite values")
    norm = float(np.linalg.norm(embedding))
    if norm < 1e-12:
        raise ValueError("e_f_voice is the zero vector")
    embedding = embedding / norm

    gender_value = float(gender)
    age_value = float(age)
    if not math.isfinite(gender_value) or gender_value not in (0.0, 1.0):
        raise ValueError(f"gender must be 0 (female) or 1 (male), got {gender!r}")
    if not math.isfinite(age_value):
        raise ValueError(f"age must be finite, got {age!r}")

    projection = np.asarray(calibration["projection"], dtype=np.float64).reshape(-1)
    beta = np.asarray(calibration["residual_beta"], dtype=np.float64).reshape(-1)
    scale = float(calibration["residual_scale"])
    bound = float(calibration["pitch_bound_semitones"])
    temperature = float(calibration["pitch_temperature"])

    raw = float(embedding @ projection)
    residual = raw - (beta[0] + beta[1] * gender_value + beta[2] * age_value)
    z = residual / (scale * temperature)
    pitch = bound * math.tanh(z)
    pitch_scale = float(2.0 ** (pitch / 12.0))

    return VoiceCharacter(
        pitch_semitones=float(pitch),
        pitch_scale=pitch_scale,
        raw_projection=raw,
        residual=float(residual),
        z=float(z),
        gender=int(gender),
        age=age_value,
        calibration_sha256=calibration_sha256 or "",
    )
