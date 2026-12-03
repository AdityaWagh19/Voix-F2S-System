"""Objective acoustic proxies for generated audio.

These are signal measurements, not perceptual ratings.  They do not measure
perceived naturalness, and this module never fabricates MOS or CMOS.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np

SAMPLE_RATE = 24000
F0_MIN_HZ = 50.0
F0_MAX_HZ = 600.0
PAUSE_MIN_SECONDS = 0.15
SILENCE_TOP_DB = 30.0
SPEECH_DYNAMIC_RANGE_DB = 30.0
SPECTRAL_TILT_MIN_KHZ = 0.1
SPECTRAL_TILT_MAX_KHZ = 8.0

CLIP_METRICS = (
    "duration_s",
    "speech_duration_s",
    "word_count",
    "words_per_second",
    "f0_median_hz",
    "f0_std_st",
    "f0_range_st",
    "f0_voiced_ratio",
    "energy_std_db",
    "pause_count",
    "pause_ratio",
    "spectral_tilt_db_per_khz",
)

_WORD_RE = re.compile(r"[A-Za-z]+(?:['\u2019][A-Za-z]+)?")


def word_count(text: Optional[str]) -> int:
    """Count whitespace-delimited English word tokens, keeping contractions."""
    if text is None:
        return 0
    return len(_WORD_RE.findall(str(text)))


def _load_audio(
    audio: Union[str, Path, np.ndarray],
    sample_rate: int,
) -> np.ndarray:
    if isinstance(audio, (str, Path)):
        import librosa

        path = Path(audio)
        if not path.is_file():
            raise FileNotFoundError(f"audio not found: {path}")
        wav, _ = librosa.load(str(path), sr=sample_rate, mono=True)
    else:
        wav = np.asarray(audio, dtype=np.float64)
        if wav.ndim == 2 and 1 in wav.shape:
            wav = wav.reshape(-1)
        if wav.ndim != 1:
            raise ValueError("audio array must be one-dimensional")
    wav = np.asarray(wav, dtype=np.float64)
    if wav.size == 0:
        raise ValueError("empty audio")
    if not np.all(np.isfinite(wav)):
        wav = np.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0)
    return wav


def _f0_stats(wav: np.ndarray, sample_rate: int) -> Dict[str, Optional[float]]:
    import librosa

    f0, voiced_flag, _ = librosa.pyin(
        wav,
        fmin=F0_MIN_HZ,
        fmax=F0_MAX_HZ,
        sr=sample_rate,
        frame_length=2048,
        hop_length=512,
        fill_na=np.nan,
    )
    voiced = f0[
        np.asarray(voiced_flag, dtype=bool) & np.isfinite(f0) & (f0 > 0.0)
    ]
    voiced_ratio = float(voiced.size) / max(1, f0.size)
    if voiced.size < 3:
        return {
            "f0_median_hz": None,
            "f0_std_st": None,
            "f0_range_st": None,
            "f0_voiced_ratio": voiced_ratio,
        }
    median = float(np.median(voiced))
    semitones = 12.0 * np.log2(voiced / median)
    return {
        "f0_median_hz": median,
        "f0_std_st": float(np.std(semitones, ddof=0)),
        "f0_range_st": float(
            np.percentile(semitones, 95) - np.percentile(semitones, 5)
        ),
        "f0_voiced_ratio": voiced_ratio,
    }


def _pause_stats(wav: np.ndarray, sample_rate: int) -> Dict[str, float]:
    import librosa

    if float(np.max(np.abs(wav))) < 1e-6:
        return {
            "speech_duration_s": 0.0,
            "pause_count": 0.0,
            "pause_ratio": 0.0,
        }
    intervals = librosa.effects.split(wav, top_db=SILENCE_TOP_DB)
    if len(intervals) == 0:
        return {
            "speech_duration_s": 0.0,
            "pause_count": 0.0,
            "pause_ratio": 0.0,
        }
    speech_samples = sum(int(end - start) for start, end in intervals)
    span_samples = int(intervals[-1][1] - intervals[0][0])
    gaps = [
        (intervals[index + 1][0] - intervals[index][1]) / sample_rate
        for index in range(len(intervals) - 1)
    ]
    gaps = [float(gap) for gap in gaps if gap > 0.0]
    return {
        "speech_duration_s": float(speech_samples / sample_rate),
        "pause_count": float(sum(1 for gap in gaps if gap >= PAUSE_MIN_SECONDS)),
        "pause_ratio": float(sum(gaps) / (span_samples / sample_rate))
        if span_samples > 0
        else 0.0,
    }


def _energy_and_tilt(
    wav: np.ndarray,
    sample_rate: int,
) -> Dict[str, Optional[float]]:
    import librosa

    n_fft = 2048
    hop_length = 512
    rms = librosa.feature.rms(y=wav, frame_length=n_fft, hop_length=hop_length)[0]
    if rms.size == 0:
        return {"energy_std_db": None, "spectral_tilt_db_per_khz": None}
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-10))
    threshold = float(np.percentile(rms_db, 95) - SPEECH_DYNAMIC_RANGE_DB)
    speech_mask = rms_db >= threshold
    if not speech_mask.any():
        speech_mask = np.ones_like(rms_db, dtype=bool)
    energy_std_db = float(np.std(rms_db[speech_mask], ddof=0))

    stft = np.abs(librosa.stft(wav, n_fft=n_fft, hop_length=hop_length)) ** 2
    frequencies = librosa.fft_frequencies(sr=sample_rate, n_fft=n_fft)
    band = (frequencies >= SPECTRAL_TILT_MIN_KHZ * 1000.0) & (
        frequencies <= SPECTRAL_TILT_MAX_KHZ * 1000.0
    )
    frames = min(stft.shape[1], speech_mask.size)
    tilt: Optional[float]
    if frames == 0 or not band.any():
        tilt = None
    else:
        power = stft[band][:, :frames][:, speech_mask[:frames]].mean(axis=1)
        power_db = 10.0 * np.log10(np.maximum(power, 1e-12))
        tilt = float(np.polyfit(frequencies[band] / 1000.0, power_db, 1)[0])
    return {
        "energy_std_db": energy_std_db,
        "spectral_tilt_db_per_khz": tilt,
    }


def extract_audio_proxies(
    audio: Union[str, Path, np.ndarray],
    *,
    text: Optional[str] = None,
    sample_rate: int = SAMPLE_RATE,
) -> Dict[str, Optional[float]]:
    """Compute objective delivery proxies for one clip."""
    wav = _load_audio(audio, sample_rate)
    metrics: Dict[str, Optional[float]] = {
        "duration_s": float(wav.size / sample_rate),
        "word_count": float(word_count(text)),
    }
    metrics.update(_pause_stats(wav, sample_rate))
    metrics.update(_f0_stats(wav, sample_rate))
    metrics.update(_energy_and_tilt(wav, sample_rate))
    speech_duration = metrics.get("speech_duration_s") or 0.0
    if text is not None and speech_duration > 0.0:
        metrics["words_per_second"] = float(metrics["word_count"] / speech_duration)
    else:
        metrics["words_per_second"] = None
    for name in CLIP_METRICS:
        metrics.setdefault(name, None)
    return {name: metrics[name] for name in CLIP_METRICS}
