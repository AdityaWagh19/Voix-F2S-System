from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from voix.training.data import train_selection_split_hash

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "audit" / "check_crema_phase3_readiness.py"

spec = importlib.util.spec_from_file_location("check_crema_phase3_readiness", SCRIPT)
assert spec and spec.loader
readiness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(readiness)


def _split_payload() -> dict:
    roles = {
        "train": [str(value) for value in range(1, 45)],
        "selection": [str(value) for value in range(45, 57)],
        "test": [str(value) for value in range(57, 61)],
    }
    return {
        "roles": roles,
        "split_hash": train_selection_split_hash(roles["train"], roles["selection"]),
        "actors": [
            {"actor_id": actor_id, "gender": "m" if int(actor_id) % 2 else "f"}
            for actor_id in sorted(sum(roles.values(), []))
        ],
    }


def test_centered_pair_tail_ignores_self_pairs():
    vectors = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
    metrics = readiness.centered_pair_tail(vectors, torch.zeros(2))
    assert metrics["n_pairs"] == 6
    assert math.isclose(metrics["p90"], 0.0, abs_tol=1e-6)
    assert metrics["frac_gt_0.5"] == 0.0


def test_residual_metrics_perfect_prediction():
    target = torch.randn(8, 4)
    center = torch.randn(4)
    metrics = readiness.residual_metrics(target.clone(), target, center)
    assert math.isclose(metrics["residual_cosine"], 1.0, rel_tol=1e-6)


def test_ridge_recovers_affine_signal():
    generator = torch.Generator().manual_seed(7)
    x_train = torch.randn(40, 5, generator=generator)
    x_selection = torch.randn(12, 5, generator=generator)
    weights = torch.tensor([[2.0], [-1.0], [0.5], [0.0], [1.0]])
    y_train = x_train @ weights + 3.0
    y_selection = x_selection @ weights + 3.0
    center = y_train.mean(dim=0)
    model = readiness.fit_ridge(x_train, y_train, x_selection, y_selection, center)
    prediction = readiness.apply_ridge(x_selection, model, center)
    metrics = readiness.residual_metrics(prediction, y_selection, center)
    assert metrics["residual_cosine"] > 0.99
    assert model["lambda"] in readiness.RIDGE_LAMBDAS


def test_fallback_summary_counts_survivors():
    payload = _split_payload()
    failed = payload["roles"]["train"][:4] + payload["roles"]["selection"][:2]
    summary = readiness.fallback_summary(payload, failed)
    assert summary["eligible_train_pool"] == 50
    assert summary["fallback_train_actors"] + summary["fallback_selection_actors"] == 50
    assert summary["meets_minimums"] is False

    large = _split_payload()
    large["roles"]["train"] = [str(value) for value in range(1, 61)]
    large["roles"]["selection"] = [str(value) for value in range(61, 81)]
    large["actors"] = [
        {
            "actor_id": actor_id,
            "gender": "m" if int(actor_id) % 2 else "f",
        }
        for actor_id in range(1, 81)
    ]
    failed = large["roles"]["train"][:2]
    summary = readiness.fallback_summary(large, failed)
    assert summary["eligible_train_pool"] == 78
    assert summary["meets_minimums"] is True


def test_verify_index_rejects_wrong_adapter_split():
    payload = _split_payload()
    frame = pd.DataFrame(
        [
            {
                "clip_id": "c1",
                "speaker_id": payload["roles"]["train"][0],
                "split": "val",
                "gender": "m",
                "path": "VideoFlash/c1.flv",
            }
        ]
    )
    with pytest.raises(ValueError, match="disagrees"):
        readiness.verify_index_against_split(frame, payload)
    frame.loc[0, "split"] = "train"
    readiness.verify_index_against_split(frame, payload)


def test_load_split_manifest_rejects_hash_drift(tmp_path: Path):
    payload = _split_payload()
    path = tmp_path / "split.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert readiness.load_split_manifest(path)["split_hash"] == payload["split_hash"]
    payload["roles"]["train"] = payload["roles"]["train"][:-1]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="split_hash"):
        readiness.load_split_manifest(path)


def _quality_inputs(actor_count: int = 2):
    speaker_ids = np.asarray(["1"] * 8 + ["2"] * 8, dtype=object)
    face_raw = np.ones((16, 4), dtype=np.float32)
    quality = np.ones((16, 12), dtype=np.float32)
    quality[:, readiness.FRAMES_USED_COLUMN] = 5.0
    arcface = np.zeros((16, 512), dtype=np.float32)
    arcface[:, 0] = 1.0
    arcface[:, 1] = 0.0
    es = torch.ones(16, 4)
    style_targets = {
        "1": {
            "style": torch.ones(4),
            "n_clips": 8,
            "reliability": 0.9,
            "split": "train",
            "gender": "m",
        },
        "2": {
            "style": torch.ones(4),
            "n_clips": 8,
            "reliability": 0.9,
            "split": "val",
            "gender": "f",
        },
    }
    dataset = SimpleNamespace(face_raw=face_raw, speaker_ids=speaker_ids)
    payload = {
        "roles": {"train": ["1"], "selection": ["2"], "test": []},
        "actors": [
            {"actor_id": "1", "gender": "m"},
            {"actor_id": "2", "gender": "f"},
        ],
    }
    demo = {"demo": np.asarray([0.0, 1.0] + [0.0] * 510, dtype=np.float32)}
    return dataset, quality, arcface, es, style_targets, payload, demo


def test_data_quality_passes_clean_actors():
    dataset, quality, arcface, es, styles, payload, demo = _quality_inputs()
    report, failures = readiness.data_quality(
        dataset=dataset,
        quality=quality,
        arcface=arcface,
        es=es,
        style_targets=styles,
        split_payload=payload,
        demo_arcface=demo,
    )
    assert report["ok"] is True
    assert failures == []
    assert all(record["pass"] for record in report["actors"])


def test_data_quality_fails_missing_actor_even_with_no_rows():
    dataset, quality, arcface, es, styles, payload, demo = _quality_inputs()
    payload["roles"]["selection"].append("3")
    payload["actors"].append({"actor_id": "3", "gender": "m"})
    report, failures = readiness.data_quality(
        dataset=dataset,
        quality=quality,
        arcface=arcface,
        es=es,
        style_targets=styles,
        split_payload=payload,
        demo_arcface=demo,
    )
    assert report["ok"] is False
    assert failures == ["3"]
    record = next(row for row in report["actors"] if row["actor_id"] == "3")
    assert "no_extracted_face_clips" in record["reasons"]


def test_data_quality_fails_unstable_faces_and_low_reliability():
    dataset, quality, arcface, es, styles, payload, demo = _quality_inputs()
    quality[:, readiness.FRAMES_USED_COLUMN] = 2.0
    styles["1"]["reliability"] = 0.5
    report, failures = readiness.data_quality(
        dataset=dataset,
        quality=quality,
        arcface=arcface,
        es=es,
        style_targets=styles,
        split_payload=payload,
        demo_arcface=demo,
    )
    assert report["ok"] is False
    assert "1" in failures
    reasons = next(row for row in report["actors"] if row["actor_id"] == "1")["reasons"]
    assert any("stable_face_clips" in reason for reason in reasons)
    assert any("style_reliability" in reason for reason in reasons)
