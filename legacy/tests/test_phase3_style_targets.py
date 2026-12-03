from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "data" / "extract_style_targets_crema.py"

spec = importlib.util.spec_from_file_location("extract_style_targets_crema", SCRIPT)
assert spec and spec.loader
style_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(style_mod)


def test_split_half_cosine_identical_and_opposite():
    vectors = [torch.tensor([1.0, 0.0]), torch.tensor([1.0, 0.0])]
    assert style_mod.split_half_cosine(vectors) == 1.0
    opposite = [torch.tensor([1.0, 0.0]), torch.tensor([-1.0, 0.0])]
    assert style_mod.split_half_cosine(opposite) == -1.0


def test_split_half_cosine_needs_two_clips():
    assert math.isnan(style_mod.split_half_cosine([torch.ones(4)]))


def test_role_mapping_uses_val_for_selection():
    payload = {
        "roles": {
            "train": ["1", "2"],
            "selection": ["3"],
            "test": ["4"],
        }
    }
    assert style_mod.role_mapping(payload) == {
        "1": "train",
        "2": "train",
        "3": "val",
        "4": "test",
    }


def test_gender_mapping():
    assert style_mod._gender("Male") == "m"
    assert style_mod._gender("f") == "f"


def test_save_artifact_round_trip(tmp_path: Path):
    output = tmp_path / "style.pt"
    manifest = tmp_path / "manifest.csv"
    split = tmp_path / "split.json"
    manifest.write_text("clip_id\n", encoding="utf-8")
    split.write_text("{}", encoding="utf-8")
    style_mod.save_artifact(
        output,
        styles=[torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])],
        speaker_ids=["a", "b"],
        clip_ids=["a1", "b1"],
        source_clip_ids=[["a1"], ["b1"]],
        n_clips=[1, 1],
        splits=["train", "val"],
        genders=["m", "f"],
        split_half_cosines=[1.0, 0.8],
        clips_per_speaker=12,
        source_manifest=manifest,
        source_split=split,
        split_hash="abc",
        source_hash="def",
    )
    payload = torch.load(output, map_location="cpu", weights_only=False)
    assert payload["schema_version"] == "StyleTargetV2"
    assert payload["speaker_ids"] == ["a", "b"]
    assert payload["split_half_cosine"] == [1.0, 0.8]
    assert tuple(payload["style"].shape) == (2, 2)
