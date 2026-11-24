from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from voix.training.data import train_selection_split_hash

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "audit" / "build_crema_phase3_provenance.py"

spec = importlib.util.spec_from_file_location(
    "build_crema_phase3_provenance", SCRIPT
)
assert spec and spec.loader
provenance = importlib.util.module_from_spec(spec)
spec.loader.exec_module(provenance)


def _roles() -> dict[str, list[str]]:
    return {
        "train": ["1002", "1003", "1004"],
        "selection": ["1005", "1006"],
        "test": ["1007"],
    }


def _split_payload(roles: dict[str, list[str]]) -> dict:
    return {
        "roles": roles,
        "split_hash": train_selection_split_hash(
            roles["train"], roles["selection"]
        ),
        "counts": {
            "train": {"actors": len(roles["train"])},
            "selection": {"actors": len(roles["selection"])},
        },
        "fallback_applied": False,
    }


def test_load_split_accepts_matching_frozen_hash(tmp_path, monkeypatch):
    roles = _roles()
    payload = _split_payload(roles)
    monkeypatch.setattr(provenance, "FROZEN_SPLIT_HASH", payload["split_hash"])
    path = tmp_path / "split.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    loaded = provenance.load_split(path)
    assert loaded["roles"]["train"] == roles["train"]


def test_load_split_rejects_drifted_hash(tmp_path, monkeypatch):
    payload = _split_payload(_roles())
    monkeypatch.setattr(provenance, "FROZEN_SPLIT_HASH", payload["split_hash"])
    payload["split_hash"] = "0" * 64
    path = tmp_path / "split.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="split hash mismatch"):
        provenance.load_split(path)


def test_load_split_rejects_unfrozen_hash(tmp_path, monkeypatch):
    payload = _split_payload(_roles())
    monkeypatch.setattr(provenance, "FROZEN_SPLIT_HASH", "0" * 64)
    path = tmp_path / "split.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="does not match the frozen"):
        provenance.load_split(path)


def test_load_media_manifest_reads_sizes(tmp_path):
    path = tmp_path / "media.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "size_bytes", "sha256"])
        writer.writeheader()
        writer.writerow({"path": "a.flv", "size_bytes": 10, "sha256": "x"})
        writer.writerow({"path": "b.flv", "size_bytes": 20, "sha256": "y"})

    sizes = provenance.load_media_manifest(path)
    assert sizes == {"a.flv": 10, "b.flv": 20}


def test_load_failure_summary_groups_reasons(tmp_path):
    path = tmp_path / "failures.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["clip_id", "speaker_id", "reason", "timestamp"]
        )
        writer.writeheader()
        writer.writerow(
            {"clip_id": "c1", "speaker_id": "s1", "reason": "audio_too_short:2.4", "timestamp": "t"}
        )
        writer.writerow(
            {"clip_id": "c2", "speaker_id": "s1", "reason": "audio_too_short:2.1", "timestamp": "t"}
        )
        writer.writerow(
            {"clip_id": "c3", "speaker_id": "s2", "reason": "no_face", "timestamp": "t"}
        )

    summary = provenance.load_failure_summary(path)
    assert summary["rows"] == 3
    assert summary["speakers"] == 2
    assert summary["reasons"] == {"audio_too_short": 2, "no_face": 1}


def test_load_style_targets_checks_split_and_duplicates(tmp_path):
    path = tmp_path / "styles.pt"
    torch.save(
        {
            "speaker_ids": ["1002", "1003"],
            "split_hash": "abc",
            "clips_per_speaker": 12,
            "split_half_cosine": [0.8, 0.9],
        },
        path,
    )
    summary = provenance.load_style_targets(path, "abc")
    assert summary["rows"] == 2
    assert summary["min_split_half_cosine"] == pytest.approx(0.8)

    with pytest.raises(ValueError, match="expected def"):
        provenance.load_style_targets(path, "def")

    torch.save(
        {
            "speaker_ids": ["1002", "1002"],
            "split_hash": "abc",
            "clips_per_speaker": 12,
            "split_half_cosine": [],
        },
        path,
    )
    with pytest.raises(ValueError, match="duplicate"):
        provenance.load_style_targets(path, "abc")
