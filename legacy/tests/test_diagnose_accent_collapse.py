"""Tests for the evaluation-only accent-collapse diagnostic.

The script is loaded by path.  Synthetic panel caches and a synthetic demo
index exercise the metric and decision paths without loading a model, GPU, or
real audio.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "evaluation" / "diagnose_accent_collapse.py"

spec = importlib.util.spec_from_file_location("diagnose_accent_collapse", SCRIPT)
assert spec is not None and spec.loader is not None
diagnose = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = diagnose
spec.loader.exec_module(diagnose)

ACCENTS = ("us", "england", "indian_english", "australian")
MODEL_LABELS = (
    "england",
    "us",
    "canada",
    "australia",
    "indian",
    "scotland",
    "ireland",
    "african",
    "malaysia",
    "newzealand",
    "southatlandtic",
    "bermuda",
    "philippines",
    "hongkong",
    "wales",
    "singapore",
)
VOICES = ("V1", "V2", "V3")
VOICE_OFFSETS = np.asarray(
    [
        [0.20, 0.10, 0.05, 0.00],
        [0.10, 0.25, 0.00, 0.05],
        [0.00, 0.05, 0.20, 0.10],
    ]
)


def _write_cache(
    path: Path,
    paths: list[str],
    features: np.ndarray,
    probs: np.ndarray,
    fingerprint: str = "test-evaluator|rev|path",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        paths=np.asarray(paths),
        features=np.asarray(features, dtype=np.float32),
        probs=np.asarray(probs, dtype=np.float32),
        model_labels=np.asarray(MODEL_LABELS),
        fingerprint=np.asarray(fingerprint),
        feature_kind=np.asarray("embedding"),
    )


def _model_label(accent: str) -> str:
    return {
        "us": "us",
        "england": "england",
        "indian_english": "indian",
        "australian": "australia",
    }[accent]


def _make_panel(tmp_path: Path, *, collapsed: bool) -> tuple[Path, Path]:
    panel = tmp_path / "panel"
    demo = tmp_path / "demo"
    rng = np.random.default_rng(7)
    centroids = np.eye(4) * 3.0

    train_paths = []
    train_features = []
    for index, accent in enumerate(ACCENTS):
        parent = "india_south_asia" if accent == "indian_english" else accent
        for sample in range(6):
            train_paths.append(
                str(tmp_path / "data" / "train" / parent / f"{accent}_{sample}.wav")
            )
            train_features.append(
                centroids[index] + rng.normal(0.0, 0.05, size=4)
            )

    test_paths = []
    test_features = []
    for index, accent in enumerate(ACCENTS):
        parent = "india_south_asia" if accent == "indian_english" else accent
        for sample in range(3):
            test_paths.append(
                str(tmp_path / "data" / "test" / parent / f"{accent}_{sample}.wav")
            )
            test_features.append(
                centroids[index] + rng.normal(0.0, 0.05, size=4)
            )

    generated_paths = []
    generated_features = []
    generated_probs = []
    rows = []
    for voice_index, voice in enumerate(VOICES):
        for accent_index, accent in enumerate(ACCENTS):
            name = f"{voice}__accent_{accent}"
            wav_path = demo / "audio" / f"{name}.wav"
            if collapsed:
                feature = VOICE_OFFSETS[voice_index]
            else:
                feature = (
                    centroids[accent_index]
                    + 0.10 * VOICE_OFFSETS[voice_index]
                )
            generated_paths.append(str(wav_path))
            generated_features.append(feature)

            probs = np.zeros(len(MODEL_LABELS))
            for label in ("us", "england", "indian", "australia"):
                probs[MODEL_LABELS.index(label)] = 0.10
            if collapsed:
                predicted = "us" if voice_index < 2 else "england"
            else:
                predicted = accent
            probs[MODEL_LABELS.index(_model_label(predicted))] = (
                0.40 if collapsed else 0.70
            )
            generated_probs.append(probs)

            rows.append(
                {
                    "name": name,
                    "voice_id": voice,
                    "track": "accent",
                    "condition": accent,
                    "wav_path": str(wav_path),
                }
            )

    _write_cache(
        panel / "cache" / "commonaccent__accent_train.npz",
        train_paths,
        np.stack(train_features),
        np.zeros((len(train_paths), len(MODEL_LABELS))),
    )
    _write_cache(
        panel / "cache" / "commonaccent__accent_test.npz",
        test_paths,
        np.stack(test_features),
        np.zeros((len(test_paths), len(MODEL_LABELS))),
    )
    _write_cache(
        panel / "cache" / "commonaccent__generated.npz",
        generated_paths,
        np.stack(generated_features),
        np.stack(generated_probs),
    )

    accuracy = 0.25 if collapsed else 1.0
    panel_report = {
        "evaluators": {
            "commonaccent": {
                "summary": {
                    "generated": {"accuracy": accuracy},
                    "gate": {"valid": True},
                }
            }
        }
    }
    (panel / "report.json").write_text(json.dumps(panel_report), encoding="utf-8")
    (panel / "predictions.csv").write_text("evaluator,split\n", encoding="utf-8")
    demo.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(demo / "index.csv", index=False)
    return panel, demo


def test_canonical_accent_aliases():
    assert diagnose._canonical_accent("india_south_asia") == "indian_english"
    assert diagnose._canonical_accent("australia") == "australian"
    assert diagnose._canonical_accent("canada") is None


def test_aligned_conditions_clear_the_support_rule(tmp_path: Path):
    panel, demo = _make_panel(tmp_path, collapsed=False)
    output = tmp_path / "out"
    report = diagnose.run_diagnostic(panel, demo, output)

    assert report["decision"]["status"] == "supported"
    assert report["generated"]["nearest_centroid_accuracy"] == 1.0
    assert report["permutation_test"]["observed_margin"] > 0
    assert report["permutation_test"]["margin_p_value"] < 0.05
    assert report["generated"]["geometry"]["voice_dominance_ratio"] < 1.25
    assert (output / "report.json").is_file()
    assert (output / "report.sha256").is_file()
    assert (output / "FINDINGS.md").is_file()


def test_collapsed_conditions_do_not_clear_the_support_rule(tmp_path: Path):
    panel, demo = _make_panel(tmp_path, collapsed=True)
    report = diagnose.run_diagnostic(panel, demo, tmp_path / "out")

    assert report["decision"]["status"] == "not_supported"
    assert report["decision"]["collapse"] is True
    assert report["generated"]["nearest_centroid_accuracy"] == 0.25
    assert report["generated"]["classifier"]["target_rank1_fraction"] == 0.25
    assert report["permutation_test"]["observed_margin"] <= 0
    assert report["generated"]["geometry"]["voice_dominance_ratio"] > 1.25
    assert any("negative" in reason for reason in report["decision"]["reasons"])


def test_existing_output_is_not_overwritten_without_flag(tmp_path: Path):
    panel, demo = _make_panel(tmp_path, collapsed=True)
    output = tmp_path / "out"
    diagnose.run_diagnostic(panel, demo, output)

    with pytest.raises(FileExistsError, match="not empty"):
        diagnose.run_diagnostic(panel, demo, output)

    diagnose.run_diagnostic(panel, demo, output, overwrite=True)


def test_report_hash_matches_sha256_file(tmp_path: Path):
    panel, demo = _make_panel(tmp_path, collapsed=True)
    output = tmp_path / "out"
    diagnose.run_diagnostic(panel, demo, output)

    report = output / "report.json"
    recorded = (output / "report.sha256").read_text(encoding="utf-8").strip()
    assert recorded == hashlib.sha256(report.read_bytes()).hexdigest()


def test_missing_cache_is_reported(tmp_path: Path):
    panel, demo = _make_panel(tmp_path, collapsed=True)
    (panel / "cache" / "commonaccent__accent_test.npz").unlink()

    with pytest.raises(FileNotFoundError, match="panel cache not found"):
        diagnose.run_diagnostic(panel, demo, tmp_path / "out")
