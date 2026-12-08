"""Tests for the high-level VoixService DTO contract (no model loading)."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from voix.service import SynthesisRequest, SynthesisResponse, VoiceCandidate


def test_preset_id_is_valid_face_input():
    req = SynthesisRequest(face_image="young_female_resonant", text="Hello")
    req.validate()  # must not raise FileNotFoundError


def test_unknown_face_input_is_rejected():
    req = SynthesisRequest(face_image="not_a_file_or_preset", text="Hello")
    with pytest.raises(FileNotFoundError, match="not a known demographic preset"):
        req.validate()


def test_request_defaults_to_no_watermark():
    req = SynthesisRequest(face_image="young_female_resonant", text="Hello")
    assert req.watermark is False


def test_deterministic_temperature_requires_one_candidate():
    req = SynthesisRequest(
        face_image="young_female_resonant",
        text="Hello",
        temperature=0.0,
        num_voices=1,
    )
    req.validate()

    req.num_voices = 2
    with pytest.raises(ValueError, match="exactly one candidate"):
        req.validate()


def test_selection_mode_is_validated():
    req = SynthesisRequest(
        face_image="young_female_resonant",
        text="Hello",
        selection="diverse",
    )
    req.validate()

    req.selection = "random"
    with pytest.raises(ValueError, match="selection must be"):
        req.validate()


def test_save_all_single_wav(tmp_path):
    response = SynthesisResponse(
        request_id="x",
        face_image="preset",
        text="Hello",
        candidates=[VoiceCandidate(index=1, waveform=np.zeros(2400, dtype=np.float32))],
    )
    paths = response.save_all(tmp_path / "one.wav")
    assert len(paths) == 1
    assert paths[0].name == "one.wav"
    assert paths[0].exists()


def test_save_all_multiple_requires_directory(tmp_path):
    response = SynthesisResponse(
        request_id="x",
        face_image="preset",
        text="Hello",
        candidates=[
            VoiceCandidate(index=1, waveform=np.zeros(2400, dtype=np.float32)),
            VoiceCandidate(index=2, waveform=np.zeros(2400, dtype=np.float32)),
        ],
    )
    with pytest.raises(ValueError, match="Pass a directory"):
        response.save_all(tmp_path / "many.wav")

    paths = response.save_all(tmp_path / "many")
    assert [p.name for p in paths] == ["voice_candidate_1.wav", "voice_candidate_2.wav"]
    assert all(p.exists() for p in paths)


def test_save_all_rejects_file_as_directory(tmp_path):
    target = tmp_path / "already_a_file"
    target.write_text("x", encoding="utf-8")
    response = SynthesisResponse(
        request_id="x",
        face_image="preset",
        text="Hello",
        candidates=[
            VoiceCandidate(index=1, waveform=np.zeros(2400, dtype=np.float32)),
            VoiceCandidate(index=2, waveform=np.zeros(2400, dtype=np.float32)),
        ],
    )
    with pytest.raises(NotADirectoryError):
        response.save_all(target)


def _tone(amplitude: float = 0.1, frequency: float = 220.0, seconds: float = 0.5):
    sample_rate = 24000
    t = np.arange(int(sample_rate * seconds), dtype=np.float32) / sample_rate
    return amplitude * np.sin(2.0 * np.pi * frequency * t)


def test_save_preserves_loudness_instead_of_peak_normalizing(tmp_path):
    """The backend already normalizes LUFS; export must not boost by peak."""
    candidate = VoiceCandidate(index=1, waveform=_tone(0.1))
    path = candidate.save(tmp_path / "quiet.wav")

    data, _ = sf.read(path)
    assert float(np.max(np.abs(data))) == pytest.approx(0.1, abs=2e-3)


def test_save_can_explicitly_peak_normalize_for_legacy_callers(tmp_path):
    candidate = VoiceCandidate(index=1, waveform=_tone(0.1))
    path = candidate.save(tmp_path / "boosted.wav", normalize_peak=True)

    data, _ = sf.read(path)
    assert float(np.max(np.abs(data))) == pytest.approx(0.90, abs=2e-3)
