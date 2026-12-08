"""Tests for the experimental style-manifold calibration."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from voix.models.style_calibration import (
    CALIBRATION_SCHEMA,
    apply_translation,
    cap_style_norm,
    face_mean_for,
    fit_translation,
    gender_for_code,
    load_calibration,
    save_calibration,
    validate_calibration,
    vector_sha256,
)


def _styles(mean: float, offsets, gender_bias: float = 0.0):
    base = np.full(256, mean, dtype=np.float64)
    rows = []
    for offset in offsets:
        row = base.copy()
        row[0] += offset
        row[1] += gender_bias
        rows.append(row)
    return np.asarray(rows)


def _calibration():
    face = {
        "female": _styles(1.0, [0.0, 0.5, -0.5]),
        "male": _styles(2.0, [0.0, 0.25, -0.25]),
    }
    real = {
        "female": _styles(3.0, [0.0, 0.5, -0.5]),
        "male": _styles(4.0, [0.0, 0.25, -0.25]),
    }
    return fit_translation(face, real, alpha=1.0)


def test_fit_recovers_gender_matched_means_and_deltas():
    calibration = _calibration()
    assert calibration["schema_version"] == CALIBRATION_SCHEMA
    female = calibration["by_gender"]["female"]
    male = calibration["by_gender"]["male"]
    assert female["delta_norm"] == pytest.approx(2.0 * np.sqrt(256), rel=1e-6)
    assert male["delta_norm"] == pytest.approx(2.0 * np.sqrt(256), rel=1e-6)
    assert female["cos_face_mean_real_mean"] == pytest.approx(1.0, rel=1e-6)
    assert female["face_mean_sha256"] == vector_sha256(
        np.asarray(female["face_mean"])
    )
    assert female["delta_sha256"] == vector_sha256(np.asarray(female["delta"]))
    validate_calibration(calibration)


def test_apply_translation_moves_mean_and_preserves_within_gender_differences():
    calibration = _calibration()
    face = torch.from_numpy(_styles(1.0, [0.0, 0.5, -0.5])).float()
    calibrated = apply_translation(face, calibration, "female", alpha=1.0)
    before = face - face.mean(dim=0, keepdim=True)
    after = calibrated - calibrated.mean(dim=0, keepdim=True)
    assert torch.allclose(before, after, atol=1e-6)
    shifted_mean = calibrated.mean(dim=0) - face.mean(dim=0)
    delta = torch.as_tensor(calibration["by_gender"]["female"]["delta"]).float()
    assert torch.allclose(shifted_mean, delta, atol=1e-6)
    # The calibrated mean is the real mean by construction.
    real_mean = torch.as_tensor(calibration["by_gender"]["female"]["real_mean"]).float()
    assert torch.allclose(calibrated.mean(dim=0), real_mean, atol=1e-6)


def test_alpha_override_and_zero_is_identity():
    calibration = _calibration()
    style = torch.zeros(1, 256)
    assert torch.equal(apply_translation(style, calibration, "male", alpha=0.0), style)
    shifted = apply_translation(style, calibration, "male", alpha=0.5)
    delta = torch.as_tensor(calibration["by_gender"]["male"]["delta"]).float()
    assert torch.allclose(shifted, 0.5 * delta, atol=1e-6)


def test_per_half_alpha_applies_only_requested_half():
    calibration = _calibration()
    style = torch.zeros(1, 256)
    delta = torch.as_tensor(calibration["by_gender"]["male"]["delta"]).float()

    timbre_only = apply_translation(
        style,
        calibration,
        "male",
        alpha=0.0,
        timbre_alpha=1.0,
        prosody_alpha=0.0,
    )
    expected_timbre = torch.zeros(256)
    expected_timbre[:128] = delta[:128]
    assert torch.allclose(timbre_only, expected_timbre.unsqueeze(0), atol=1e-6)

    prosody_only = apply_translation(
        style,
        calibration,
        "male",
        alpha=0.0,
        timbre_alpha=0.0,
        prosody_alpha=1.0,
    )
    expected_prosody = torch.zeros(256)
    expected_prosody[128:] = delta[128:]
    assert torch.allclose(prosody_only, expected_prosody.unsqueeze(0), atol=1e-6)


def test_deviation_gain_matches_mean_and_scales_spread():
    calibration = _calibration()
    style = torch.as_tensor(
        _styles(2.0, [0.0, 0.25, -0.25])[1], dtype=torch.float32
    ).unsqueeze(0)
    face_mean = face_mean_for(calibration, "male").float()
    real_mean = torch.as_tensor(
        calibration["by_gender"]["male"]["real_mean"], dtype=torch.float32
    )
    delta = torch.as_tensor(
        calibration["by_gender"]["male"]["delta"], dtype=torch.float32
    )

    unchanged = apply_translation(style, calibration, "male", alpha=1.0)
    assert torch.allclose(unchanged, style + delta, atol=1e-6)

    gained = apply_translation(
        style, calibration, "male", alpha=1.0, deviation_gain=2.0
    )
    assert torch.allclose(
        gained - real_mean, 2.0 * (style - face_mean), atol=1e-5
    )

    # Alpha still controls the mean shift independently of the spread gain.
    half = apply_translation(
        style, calibration, "male", alpha=0.5, deviation_gain=2.0
    )
    expected_half = (
        face_mean + 2.0 * (style - face_mean) + 0.5 * delta
    )
    assert torch.allclose(half, expected_half, atol=1e-5)


def test_save_load_roundtrip(tmp_path: Path):
    calibration = _calibration()
    path = save_calibration(tmp_path / "calibration.json", calibration)
    loaded = load_calibration(path)
    assert loaded["schema_version"] == CALIBRATION_SCHEMA
    assert loaded["by_gender"]["female"]["delta"] == calibration["by_gender"]["female"]["delta"]
    assert json.loads(path.read_text(encoding="utf-8"))["method"] == calibration["method"]


def test_validation_rejects_wrong_width():
    calibration = _calibration()
    calibration["by_gender"]["female"]["delta"] = [0.0] * 128
    with pytest.raises(ValueError, match="expected \\(256,\\)"):
        validate_calibration(calibration)


def test_apply_rejects_wrong_style_width():
    calibration = _calibration()
    with pytest.raises(ValueError, match="last dimension 256"):
        apply_translation(torch.zeros(1, 128), calibration, "female")


def test_gender_code_mapping():
    assert gender_for_code(0) == "female"
    assert gender_for_code(1) == "male"


def test_cap_style_norm_leaves_in_distribution_styles_untouched():
    style = torch.tensor([[3.0, 4.0] + [0.0] * 254])
    capped, info = cap_style_norm(style, 10.0)

    assert capped is style
    assert info["applied"] is False
    assert info["original_norm"] == pytest.approx(5.0)
    assert info["scale"] == 1.0


def test_cap_style_norm_rescales_outliers_to_the_cap():
    style = torch.tensor([[6.0, 8.0] + [0.0] * 254])
    capped, info = cap_style_norm(style, 5.0)

    assert info["applied"] is True
    assert info["original_norm"] == pytest.approx(10.0)
    assert float(torch.linalg.vector_norm(capped).item()) == pytest.approx(5.0)
    assert torch.allclose(capped, style * 0.5)


def test_packaged_serving_artifact_is_valid_and_carries_norm_caps():
    from voix.utils.paths import package_path

    path = package_path("data", "calibration", "style_calibration_v1.json")
    calibration = load_calibration(path)

    assert calibration["schema_version"] == CALIBRATION_SCHEMA
    caps = calibration["norm_caps_p95"]
    assert caps["female"] == pytest.approx(3.7179350588596396)
    assert caps["male"] == pytest.approx(3.8083506138081766)
    assert calibration["serving_artifact"]["real_style_bank_sha256"] == (
        "edd3428481f53ddfcf12de7eea0145b92f7c5217a3d857afbc919b4150a61959"
    )
