"""Tests for the demo-only face-derived voice-character sketch.

These tests use synthetic 192-D embeddings and a synthetic calibration so they
never load the CFVN checkpoint, a face image, or the TTS backend.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from voix.inference.voice_character import (
    CALIBRATION_SCHEMA,
    EMBEDDING_DIM,
    METHOD,
    character_from_embedding,
    load_calibration,
    save_calibration,
    validate_calibration,
    vector_sha256,
)

ROOT = Path(__file__).resolve().parent.parent
ARTIFACT = ROOT / "results" / "audit" / "voice_character" / "calibration.json"
DEMO_SCRIPT = ROOT / "scripts" / "demo" / "generate_character_demo.py"


def _calibration(**overrides):
    projection = np.zeros(EMBEDDING_DIM, dtype=np.float64)
    projection[0] = 1.0
    payload = {
        "schema_version": CALIBRATION_SCHEMA,
        "method": METHOD,
        "embedding_dim": EMBEDDING_DIM,
        "projection": projection.tolist(),
        "projection_sha256": vector_sha256(projection),
        "residual_beta": [0.10, 0.05, -0.002],
        "residual_scale": 0.25,
        "pitch_bound_semitones": 1.75,
        "pitch_temperature": 1.0,
    }
    payload.update(overrides)
    return payload


def _embedding(primary: float, secondary: float = 0.0) -> np.ndarray:
    vector = np.zeros(EMBEDDING_DIM, dtype=np.float64)
    vector[0] = primary
    vector[1] = secondary
    return vector


def test_character_is_deterministic():
    calibration = _calibration()
    first = character_from_embedding(_embedding(1.0, 0.5), 0, 30.0, calibration)
    second = character_from_embedding(_embedding(1.0, 0.5), 0, 30.0, calibration)
    assert first.to_dict() == second.to_dict()


def test_character_ignores_embedding_magnitude():
    calibration = _calibration()
    small = character_from_embedding(_embedding(0.5, 0.25), 1, 40.0, calibration)
    large = character_from_embedding(_embedding(5.0, 2.5), 1, 40.0, calibration)
    assert small.pitch_semitones == pytest.approx(large.pitch_semitones, abs=1e-12)


def test_raw_projection_is_face_only_and_gender_age_shift_the_residual():
    calibration = _calibration()
    embedding = _embedding(1.0, 0.5)
    female = character_from_embedding(embedding, 0, 30.0, calibration)
    male = character_from_embedding(embedding, 1, 30.0, calibration)
    older = character_from_embedding(embedding, 0, 40.0, calibration)

    assert female.raw_projection == pytest.approx(male.raw_projection, abs=1e-12)
    assert female.raw_projection == pytest.approx(older.raw_projection, abs=1e-12)
    # residual = raw - (b0 + b1 * gender + b2 * age)
    assert male.residual - female.residual == pytest.approx(-0.05, abs=1e-12)
    assert older.residual - female.residual == pytest.approx(0.02, abs=1e-12)
    assert male.pitch_semitones < female.pitch_semitones
    assert older.pitch_semitones > female.pitch_semitones


def test_different_faces_get_different_characters():
    calibration = _calibration()
    first = character_from_embedding(_embedding(1.0, 0.0), 0, 30.0, calibration)
    second = character_from_embedding(_embedding(1.0, 1.0), 0, 30.0, calibration)
    assert first.residual != pytest.approx(second.residual, abs=1e-6)
    assert first.pitch_semitones != pytest.approx(second.pitch_semitones, abs=1e-6)


def test_pitch_is_bounded_and_scale_matches_semitones():
    calibration = _calibration(
        residual_beta=[0.0, 0.0, 0.0],
        residual_scale=1e-6,
    )
    positive = character_from_embedding(_embedding(1.0), 0, 30.0, calibration)
    negative = character_from_embedding(_embedding(-1.0), 0, 30.0, calibration)

    bound = calibration["pitch_bound_semitones"]
    assert positive.pitch_semitones == pytest.approx(bound, abs=1e-6)
    assert negative.pitch_semitones == pytest.approx(-bound, abs=1e-6)
    for character in (positive, negative):
        assert abs(character.pitch_semitones) <= bound
        assert character.pitch_scale == pytest.approx(
            2.0 ** (character.pitch_semitones / 12.0), abs=1e-12
        )


def test_pitch_temperature_reduces_the_offset():
    base = _calibration()
    warmer = _calibration(pitch_temperature=2.0)
    embedding = _embedding(1.0, 0.5)
    assert abs(
        character_from_embedding(embedding, 0, 30.0, warmer).pitch_semitones
    ) < abs(character_from_embedding(embedding, 0, 30.0, base).pitch_semitones)


def test_character_rejects_bad_embeddings_and_metadata():
    calibration = _calibration()
    with pytest.raises(ValueError, match="shape"):
        character_from_embedding(np.zeros(EMBEDDING_DIM - 1), 0, 30.0, calibration)
    with pytest.raises(ValueError, match="zero vector"):
        character_from_embedding(np.zeros(EMBEDDING_DIM), 0, 30.0, calibration)
    with pytest.raises(ValueError, match="non-finite"):
        bad = _embedding(1.0)
        bad[0] = np.nan
        character_from_embedding(bad, 0, 30.0, calibration)
    with pytest.raises(ValueError, match="gender"):
        character_from_embedding(_embedding(1.0), 2, 30.0, calibration)
    with pytest.raises(ValueError, match="age"):
        character_from_embedding(_embedding(1.0), 0, float("inf"), calibration)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"schema_version": "other"}, "schema"),
        ({"method": "other"}, "method"),
        ({"embedding_dim": 128}, "embedding_dim"),
        ({"projection": [1.0] * 191}, "projection"),
        ({"projection": [2.0] + [0.0] * 191}, "unit-norm"),
        ({"residual_beta": [0.1, 0.2]}, "residual_beta"),
        ({"residual_scale": 0.0}, "residual_scale"),
        ({"pitch_bound_semitones": 0.0}, "pitch_bound_semitones"),
        ({"pitch_bound_semitones": 99.0}, "pitch_bound_semitones"),
        ({"pitch_temperature": 0.0}, "pitch_temperature"),
    ],
)
def test_validation_rejects_bad_calibration(overrides, match):
    with pytest.raises(ValueError, match=match):
        validate_calibration(_calibration(**overrides))


def test_save_load_roundtrip(tmp_path: Path):
    calibration = _calibration()
    path = save_calibration(tmp_path / "calibration.json", calibration)
    loaded = load_calibration(path)
    assert loaded == calibration
    assert json.loads(path.read_text(encoding="utf-8"))["method"] == METHOD


@pytest.mark.skipif(
    not ARTIFACT.is_file(), reason="voice-character calibration artifact not present"
)
def test_calibration_artifact_is_valid_and_honest():
    calibration = load_calibration(ARTIFACT)
    assert calibration["method"] == METHOD
    assert calibration["pitch_bound_semitones"] <= 1.75
    assert calibration["claims"] == {
        "learned_identity": False,
        "human_validated": False,
        "heuristic_character_sketch": True,
    }
    assert calibration["fit"]["n_train_rows"] > 0
    assert 0.0 < calibration["fit"]["explained_variance_ratio_pc1"] < 1.0


def _load_demo_module():
    spec = importlib.util.spec_from_file_location(
        "generate_character_demo", DEMO_SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_demo_defaults_are_deterministic():
    module = _load_demo_module()
    args = module.parse_args([])
    assert args.candidates == 1
    assert args.temperature == 0.0
    assert args.alpha == 0.18
    assert args.beta == 0.22
    assert len(args.faces) == 3
    assert args.style_bank.name == "real_style_bank.json"


def test_style_norm_caps_are_per_gender_p95():
    module = _load_demo_module()
    bank = {
        "entries": [
            {"gender": "female", "style_vector": [3.0, 4.0]},
            {"gender": "female", "style_vector": [0.0, 6.0]},
            {"gender": "female", "style_vector": [8.0, 0.0]},
            {"gender": "male", "style_vector": [1.0, 0.0]},
            {"gender": "male", "style_vector": [2.0, 0.0]},
        ]
    }
    caps = module._style_norm_caps(bank)
    assert caps["female"] == pytest.approx(np.percentile([5.0, 6.0, 8.0], 95))
    assert caps["male"] == pytest.approx(np.percentile([1.0, 2.0], 95))


def test_style_norm_cap_only_rescales_outliers():
    from voix.models.style_calibration import cap_style_norm

    in_range = torch.tensor([[3.0, 4.0]])
    unchanged, info = cap_style_norm(in_range, 5.0)
    assert torch.equal(unchanged, in_range)
    assert info["applied"] is False
    assert info["scale"] == 1.0

    outlier = torch.tensor([[6.0, 8.0]])
    capped, info = cap_style_norm(outlier, 5.0)
    assert float(torch.linalg.vector_norm(capped)) == pytest.approx(5.0, abs=1e-6)
    assert info["applied"] is True
    assert info["original_norm"] == pytest.approx(10.0)
    assert info["scale"] == pytest.approx(0.5)
    # Rescaling changes magnitude only, not direction.
    assert torch.allclose(
        capped / torch.linalg.vector_norm(capped),
        outlier / torch.linalg.vector_norm(outlier),
        atol=1e-6,
    )


def test_style_bank_hash_is_verified(tmp_path: Path):
    module = _load_demo_module()
    bank_path = tmp_path / "bank.json"
    bank_path.write_text(
        json.dumps({"entries": [{"gender": "female", "style_vector": [1.0]}]}),
        encoding="utf-8",
    )
    module._load_style_bank(bank_path)
    with pytest.raises(ValueError, match="hash mismatch"):
        module._load_style_bank(bank_path, "0" * 64)



def test_demo_face_ids_are_sanitized_and_unique():
    module = _load_demo_module()
    used: set[str] = set()
    assert module._face_id(Path("C1_02 young male.jpg"), used) == "C1_02"
    assert module._face_id(Path("C1_02_other.jpg"), used) == "C1_02_2"
    assert module._face_id(Path("unlabeled face.png"), used) == "unlabeled_face"


def test_demo_validation_rejects_deterministic_multi_candidate(tmp_path: Path):
    module = _load_demo_module()
    face = tmp_path / "face.jpg"
    face.write_bytes(b"not-an-image")
    calibration = tmp_path / "calibration.json"
    calibration.write_text("{}", encoding="utf-8")
    args = module.parse_args(
        [
            "--faces",
            str(face),
            "--character-calibration",
            str(calibration),
            "--temperature",
            "0",
            "--candidates",
            "2",
        ]
    )
    with pytest.raises(ValueError, match="deterministic mode"):
        module._validate_args(args)


def test_demo_validation_rejects_missing_face_and_calibration(tmp_path: Path):
    module = _load_demo_module()
    calibration = tmp_path / "calibration.json"
    calibration.write_text("{}", encoding="utf-8")
    missing = tmp_path / "missing.jpg"
    args = module.parse_args(
        [
            "--faces",
            str(missing),
            "--character-calibration",
            str(calibration),
        ]
    )
    with pytest.raises(FileNotFoundError, match="face image not found"):
        module._validate_args(args)

    face = tmp_path / "face.jpg"
    face.write_bytes(b"not-an-image")
    args = module.parse_args(
        [
            "--faces",
            str(face),
            "--character-calibration",
            str(tmp_path / "missing.json"),
        ]
    )
    with pytest.raises(FileNotFoundError, match="character calibration not found"):
        module._validate_args(args)


def test_demo_validation_rejects_missing_style_bank(tmp_path: Path):
    module = _load_demo_module()
    face = tmp_path / "face.jpg"
    face.write_bytes(b"not-an-image")
    calibration = tmp_path / "calibration.json"
    calibration.write_text("{}", encoding="utf-8")
    args = module.parse_args(
        [
            "--faces",
            str(face),
            "--character-calibration",
            str(calibration),
            "--style-bank",
            str(tmp_path / "missing-bank.json"),
        ]
    )
    with pytest.raises(FileNotFoundError, match="style bank not found"):
        module._validate_args(args)
