from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from voix.models.adapter import StyleAdapter
from voix.training.data import CleanFeatureDataset, validate_scaler_for_dataset

ROOT = Path(__file__).resolve().parent.parent
TRAINER = ROOT / "voix" / "training" / "trainer_adapter_cfvn.py"

spec = importlib.util.spec_from_file_location("trainer_adapter_cfvn", TRAINER)
assert spec and spec.loader
trainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trainer)


def _dataset() -> CleanFeatureDataset:
    speaker_ids = np.asarray(["a", "a", "b", "b"], dtype=object)
    return CleanFeatureDataset(
        face_raw=np.zeros((4, 3), dtype=np.float32),
        speaker_raw=np.zeros((4, 2), dtype=np.float32),
        speaker_ids=speaker_ids,
        split=np.asarray(["train", "train", "val", "val"], dtype=object),
        clip_ids=np.asarray(["a1", "a2", "b1", "b2"], dtype=object),
        hdf5_index=np.arange(4, dtype=np.int64),
        gender=np.asarray(["m", "m", "f", "f"], dtype=object),
    )


def _scaler() -> dict:
    return {
        "schema_version": "FaceFeatureV2",
        "face_key": "face_features",
        "face_mean": torch.zeros(3),
        "face_std": torch.ones(3),
        "n_train": 999,
        "n_train_speakers": 999,
    }


def test_phase3_flags_are_exposed(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["trainer", "--init-adapter", "checkpoints/source.pt", "--allow-external-scaler"],
    )
    args = trainer.parse_args()
    assert str(args.init_adapter).endswith("checkpoints\\source.pt") or str(
        args.init_adapter
    ).endswith("checkpoints/source.pt")
    assert args.allow_external_scaler is True


def test_external_scaler_bypass_is_narrow():
    dataset = _dataset()
    with pytest.raises(ValueError, match="train rows"):
        validate_scaler_for_dataset(_scaler(), dataset, face_key="face_features")
    allowed = validate_scaler_for_dataset(
        _scaler(),
        dataset,
        face_key="face_features",
        allow_external=True,
    )
    assert allowed["n_train"] == 999

    wrong_dim = _scaler()
    wrong_dim["face_mean"] = torch.zeros(4)
    with pytest.raises(ValueError, match="dimension"):
        validate_scaler_for_dataset(
            wrong_dim,
            dataset,
            face_key="face_features",
            allow_external=True,
        )


def _scaler_manifest(tmp_path: Path, digest: str) -> Path:
    path = tmp_path / "artifacts_scaler.yaml"
    path.write_text(
        "\n".join(
            [
                "schema_version: 1",
                'description: "test manifest"',
                "artifacts:",
                "  - id: face_scaler_v2",
                '    name: "FaceFeatureV2 scaler"',
                '    path: "data/processed/voxceleb2_v2/face_scaler_v2.pt"',
                '    role: "face features"',
                "    required: true",
                f'    sha256: "{digest}"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def test_external_scaler_sha_is_checked(tmp_path: Path):
    scaler = tmp_path / "scaler.pt"
    scaler.write_bytes(b"frozen scaler bytes")
    digest = trainer.sha256_file(scaler)
    manifest = _scaler_manifest(tmp_path, digest)
    info = trainer.verify_manifest_artifact(
        scaler,
        "face_scaler_v2",
        manifest_path=manifest,
        label="--scaler",
    )
    assert info["sha256"] == digest
    assert info["artifact_id"] == "face_scaler_v2"

    scaler.write_bytes(b"tampered scaler bytes")
    with pytest.raises(ValueError, match="--scaler SHA-256 mismatch"):
        trainer.verify_manifest_artifact(
            scaler,
            "face_scaler_v2",
            manifest_path=manifest,
            label="--scaler",
        )


def _manifest(tmp_path: Path, digest: str) -> Path:
    path = tmp_path / "artifacts.yaml"
    path.write_text(
        "\n".join(
            [
                "schema_version: 1",
                'description: "test manifest"',
                "artifacts:",
                "  - id: style_adapter",
                '    name: "StyleAdapter"',
                '    path: "checkpoints/fake_adapter.pt"',
                '    role: "identity"',
                "    required: true",
                f'    sha256: "{digest}"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def test_verify_canonical_adapter_checks_sha(tmp_path: Path):
    checkpoint = tmp_path / "fake_adapter.pt"
    checkpoint.write_bytes(b"canonical adapter bytes")
    digest = trainer.sha256_file(checkpoint)
    manifest = _manifest(tmp_path, digest)
    info = trainer.verify_canonical_adapter(checkpoint, manifest_path=manifest)
    assert info["sha256"] == digest

    checkpoint.write_bytes(b"tampered adapter bytes")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        trainer.verify_canonical_adapter(checkpoint, manifest_path=manifest)


def _canonical_checkpoint(tmp_path: Path) -> tuple[Path, StyleAdapter]:
    model = StyleAdapter(in_dim=4, hidden_dim=8, out_dim=6, dropout=0.0)
    path = tmp_path / "canonical.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "hparams": {"in_dim": 4, "hidden_dim": 8, "out_dim": 6, "dropout": 0.0},
            "epoch": 12,
        },
        path,
    )
    return path, model


def test_init_state_allows_only_whitening_buffers(tmp_path: Path):
    path, canonical = _canonical_checkpoint(tmp_path)
    candidate = StyleAdapter(
        in_dim=4, hidden_dim=8, out_dim=6, dropout=0.0, whiten_input=True
    )
    checkpoint, keys = trainer.load_adapter_initial_state(
        candidate, path, whiten_input=True
    )
    assert checkpoint["epoch"] == 12
    assert keys["missing_keys"] == ["input_mean", "input_whiten"]
    assert keys["unexpected_keys"] == []
    for name, value in canonical.state_dict().items():
        assert torch.equal(candidate.state_dict()[name], value)


def test_init_state_strict_without_whitening(tmp_path: Path):
    path, canonical = _canonical_checkpoint(tmp_path)
    candidate = StyleAdapter(in_dim=4, hidden_dim=8, out_dim=6, dropout=0.0)
    _, keys = trainer.load_adapter_initial_state(candidate, path, whiten_input=False)
    assert keys["missing_keys"] == []
    assert keys["unexpected_keys"] == []


def test_init_state_rejects_missing_non_buffer_key(tmp_path: Path):
    path, _ = _canonical_checkpoint(tmp_path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["model_state_dict"].pop("net.0.weight")
    torch.save(payload, path)
    candidate = StyleAdapter(
        in_dim=4, hidden_dim=8, out_dim=6, dropout=0.0, whiten_input=True
    )
    with pytest.raises(ValueError, match="exactly input_mean"):
        trainer.load_adapter_initial_state(candidate, path, whiten_input=True)


def test_init_state_rejects_unexpected_key(tmp_path: Path):
    path, _ = _canonical_checkpoint(tmp_path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["model_state_dict"]["bogus"] = torch.zeros(1)
    torch.save(payload, path)
    candidate = StyleAdapter(
        in_dim=4, hidden_dim=8, out_dim=6, dropout=0.0, whiten_input=True
    )
    with pytest.raises(ValueError, match="unexpected keys"):
        trainer.load_adapter_initial_state(candidate, path, whiten_input=True)


def test_init_state_rejects_hparam_mismatch(tmp_path: Path):
    path, _ = _canonical_checkpoint(tmp_path)
    candidate = StyleAdapter(
        in_dim=4, hidden_dim=16, out_dim=6, dropout=0.0, whiten_input=True
    )
    with pytest.raises(ValueError, match="hidden_dim"):
        trainer.load_adapter_initial_state(candidate, path, whiten_input=True)
