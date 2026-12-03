from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from voix.training.data import train_selection_split_hash

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "audit" / "check_grid_phase3_readiness.py"
CREMA_SCRIPT = ROOT / "scripts" / "audit" / "check_crema_phase3_readiness.py"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


readiness = _load(SCRIPT, "check_grid_phase3_readiness")
crema = _load(CREMA_SCRIPT, "check_crema_phase3_readiness")


def _frozen_payload() -> dict:
    roles = {role: list(values) for role, values in readiness.EXPECTED_ROLES.items()}
    assert (
        train_selection_split_hash(roles["train"], roles["selection"])
        == readiness.EXPECTED_SPLIT_HASH
    )
    actors = []
    for role, values in roles.items():
        male_count = readiness.EXPECTED_GENDER_COUNTS[role]["m"]
        for index, talker in enumerate(values):
            actors.append(
                {
                    "actor_id": talker,
                    "gender": "m" if index < male_count else "f",
                    "split_role": role,
                }
            )
    counts = {
        role: {
            "actors": readiness.EXPECTED_COUNTS[role]["actors"],
            "clips": readiness.EXPECTED_COUNTS[role]["clips"],
        }
        for role in roles
    }
    return {
        "status": "frozen",
        "split_hash": readiness.EXPECTED_SPLIT_HASH,
        "frozen_before_download": True,
        "activation_approved": True,
        "roles": roles,
        "actors": actors,
        "counts": counts,
    }


def _write_split(tmp_path: Path, payload: dict) -> tuple[Path, Path]:
    manifest = tmp_path / "split_manifest.json"
    tracked = tmp_path / "split.json"
    text = json.dumps(payload, indent=2)
    manifest.write_text(text, encoding="utf-8")
    tracked.write_text(text, encoding="utf-8")
    return manifest, tracked


def test_frozen_split_accepts_the_registered_lists(tmp_path: Path):
    manifest, tracked = _write_split(tmp_path, _frozen_payload())
    payload = readiness.verify_frozen_split(manifest, tracked)
    assert payload["split_hash"] == readiness.EXPECTED_SPLIT_HASH


def test_frozen_split_rejects_talker_substitution(tmp_path: Path):
    payload = _frozen_payload()
    payload["roles"]["test"][0], payload["roles"]["test"][1] = (
        payload["roles"]["test"][1],
        payload["roles"]["test"][0],
    )
    manifest, tracked = _write_split(tmp_path, payload)
    with pytest.raises(ValueError, match="frozen 19/6/8"):
        readiness.verify_frozen_split(manifest, tracked)


def test_policy_promotes_test_failure_to_no_go():
    report = {
        "actors": [
            {"actor_id": "s1", "pass": True, "required": True},
            {"actor_id": "s5", "pass": False, "required": False},
        ],
        "required_failures": [],
        "report_only_failures": ["s5"],
        "ok": True,
    }
    result = readiness.enforce_frozen_talker_policy(report)
    assert result["ok"] is False
    assert result["required_failures"] == ["s5"]
    assert result["report_only_failures"] == []
    assert all(row["required"] for row in result["actors"])
    assert result["policy"]["re_ranking_fallback"] is False


def test_style_summary_flags_short_and_unreliable_talkers():
    summary = readiness.style_artifact_summary(
        {
            "s1": {"n_clips": 12, "reliability": 0.95},
            "s2": {"n_clips": 8, "reliability": 0.50},
        }
    )
    assert summary["all_talkers_have_12_clips"] is False
    assert summary["min_clips"] == 8
    assert summary["below_0_70"] == ["s2"]


def _grid_index(payload: dict) -> pd.DataFrame:
    adapter_roles = {"train": "train", "selection": "val", "test": "test"}
    genders = {row["actor_id"]: row["gender"] for row in payload["actors"]}
    rows = []
    for role, talkers in payload["roles"].items():
        for talker in talkers:
            for number in range(readiness.CLIPS_PER_TALKER):
                clip_id = f"{talker}_clip{number:02d}"
                rows.append(
                    {
                        "clip_id": clip_id,
                        "speaker_id": talker,
                        "split": adapter_roles[role],
                        "gender": genders[talker],
                        "path": f"{talker}/{clip_id}.mpg",
                    }
                )
    return pd.DataFrame(rows)


def test_grid_index_requires_396_rows_and_12_clips_per_talker():
    payload = _frozen_payload()
    frame = _grid_index(payload)
    summary = readiness.verify_grid_index(frame, payload, crema)
    assert summary["rows"] == 396
    assert summary["talkers"] == 33

    moved = frame.drop(index=0).copy()
    extra = moved.iloc[[0]].copy()
    extra["clip_id"] = "s2_extra"
    extra["speaker_id"] = "s2"
    unbalanced = pd.concat([moved, extra], ignore_index=True)
    with pytest.raises(ValueError, match="12 clips per talker"):
        readiness.verify_grid_index(unbalanced, payload, crema)
