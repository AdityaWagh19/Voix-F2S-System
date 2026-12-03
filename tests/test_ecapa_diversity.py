"""End-to-end check that distinct faces map to distinct speaker embeddings.

This used to run model construction at import time and print diagnostics.  It is
now an artifact-gated test: a missing V2 checkpoint skips, and a collapsed
CFVN fails instead of printing numbers nobody asserts on.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from voix.inference.pipeline import VoixPipeline
from voix.utils.paths import project_path

FACE_IDS = ["C1_01", "C1_02", "C2_11"]


def _resolve_face(face_id: str) -> Path:
    """Resolve a face ID to a local fixture, preferring an exact filename."""
    root = project_path("data", "test_subjects")
    exact = root / f"{face_id}.jpg"
    if exact.is_file():
        return exact
    matches = sorted(root.glob(f"{face_id}_*.jpg")) if root.is_dir() else []
    return matches[0] if matches else exact

TEXT = (
    "The human voice reflects both physical anatomy and lived culture, "
    "carrying the unique cadence of personal identity."
)


@pytest.mark.neural
def test_distinct_faces_produce_distinct_speaker_embeddings(v2_artifacts):
    pipeline = VoixPipeline(
        device="cpu",
        enable_watermarking=False,
        tts_use_neural=False,
    )

    embeddings = {}
    for face_id in FACE_IDS:
        face_path = _resolve_face(face_id)
        if not face_path.exists():
            pytest.skip(f"face fixture missing: {face_path}")
        results = pipeline.generate(
            face_input=str(face_path),
            text=TEXT,
            num_voices=1,
            temperature=1.0,
            watermark=False,
        )
        embeddings[face_id] = results[0]["speaker_embedding"].numpy().flatten()

    names = list(embeddings)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a = embeddings[names[i]]
            b = embeddings[names[j]]
            cosine = float(
                np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
            )
            assert np.isfinite(cosine)
            assert cosine < 0.99, (
                f"{names[i]} and {names[j]} map to nearly identical "
                f"embeddings (cosine={cosine:.4f})"
            )
