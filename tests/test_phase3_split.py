from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "data" / "build_crema_phase3_split.py"

spec = importlib.util.spec_from_file_location("build_crema_phase3_split", SCRIPT)
assert spec and spec.loader
split_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(split_mod)


def _manifest_frame(
    *,
    male_train: int = 41,
    female_train: int = 32,
    male_val: int = 2,
    female_val: int = 7,
    male_test: int = 5,
    female_test: int = 4,
) -> pd.DataFrame:
    rows = []
    actor_number = 1000

    def add(count: int, sex: str, official: str) -> None:
        nonlocal actor_number
        for _ in range(count):
            actor_id = str(actor_number)
            actor_number += 1
            for sentence_index in range(12):
                clip_id = f"{actor_id}_S{sentence_index:02d}_NEU_XX"
                rows.append(
                    {
                        "clip_id": clip_id,
                        "actor_id": actor_id,
                        "intended_emotion": "neutral",
                        "split": official,
                        "sex": sex,
                        "path": f"AudioWAV/{clip_id}.wav",
                        "intensity": "XX",
                        "duration_sec": "2.0",
                    }
                )
            # One non-neutral clip proves the index keeps neutral rows only.
            rows.append(
                {
                    "clip_id": f"{actor_id}_S00_ANG_XX",
                    "actor_id": actor_id,
                    "intended_emotion": "angry",
                    "split": official,
                    "sex": sex,
                    "path": f"AudioWAV/{actor_id}_S00_ANG_XX.wav",
                    "intensity": "XX",
                    "duration_sec": "2.0",
                }
            )

    add(male_train, "Male", "train")
    add(female_train, "Female", "train")
    add(male_val, "Male", "val")
    add(female_val, "Female", "val")
    add(male_test, "Male", "test")
    add(female_test, "Female", "test")
    return pd.DataFrame(rows)


def _neutral_frame() -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = _manifest_frame()
    neutral = split_mod.load_neutral_manifest_from_frame(frame)
    return neutral, split_mod.actor_table(neutral)


def test_primary_split_is_gender_stratified_and_disjoint():
    neutral, actors = _neutral_frame()
    roles = split_mod.choose_primary_roles(actors)

    assert len(roles["train"]) == 57
    assert len(roles["selection"]) == 16
    assert len(roles["test"]) == 18
    table = actors.set_index("actor_id")
    assert sum(table.loc[roles["train"], "gender"] == "m") == 32
    assert sum(table.loc[roles["train"], "gender"] == "f") == 25
    assert sum(table.loc[roles["selection"], "gender"] == "m") == 9
    assert sum(table.loc[roles["selection"], "gender"] == "f") == 7
    assert not set(roles["train"]) & set(roles["selection"])
    assert not set(roles["train"]) & set(roles["test"])
    assert not set(roles["selection"]) & set(roles["test"])


def test_primary_hash_matches_frozen_constant_shape():
    neutral, actors = _neutral_frame()
    roles = split_mod.choose_primary_roles(actors)
    digest = split_mod._split_hash(roles)
    assert len(digest) == 64
    assert all(character in "0123456789abcdef" for character in digest)


def test_index_is_neutral_only_and_maps_selection_to_val():
    neutral, actors = _neutral_frame()
    roles = split_mod.choose_primary_roles(actors)
    index = split_mod.build_index(neutral, roles, videos_root=ROOT)
    assert len(index) == len(neutral)
    assert set(index["intended_emotion"]) == {"neutral"}
    assert set(index["split"]) == {"train", "val", "test"}
    assert set(index.loc[index["split_role"] == "selection", "split"]) == {"val"}
    assert set(index.loc[index["split_role"] == "test", "split"]) == {"test"}
    assert index["clip_id"].is_unique
    assert index["path"].str.match(r"^VideoFlash/.+_NEU_XX\.flv$").all()


def test_fallback_preserves_gender_proportions_and_minimums():
    _, actors = _neutral_frame()
    primary = split_mod.choose_primary_roles(actors)
    excluded = primary["train"][:5] + primary["train"][32:37]
    fallback = split_mod.choose_fallback_roles(actors, excluded)

    table = actors.set_index("actor_id")
    assert len(fallback["train"]) >= split_mod.MIN_TRAIN_ACTORS
    assert len(fallback["selection"]) >= split_mod.MIN_SELECTION_ACTORS
    assert not set(excluded) & (set(fallback["train"]) | set(fallback["selection"]))
    for gender in ("m", "f"):
        eligible = sum(
            1
            for actor_id in fallback["train"] + fallback["selection"]
            if table.loc[actor_id, "gender"] == gender
        )
        train = sum(
            1
            for actor_id in fallback["train"]
            if table.loc[actor_id, "gender"] == gender
        )
        assert train == int(0.78 * eligible)


def test_fallback_aborts_below_minimums():
    _, actors = _neutral_frame()
    primary = split_mod.choose_primary_roles(actors)
    with pytest.raises(ValueError, match="at least 44"):
        split_mod.choose_fallback_roles(actors, primary["train"][:20])


def test_write_manifest_requires_allow_new_split(tmp_path: Path):
    neutral, actors = _neutral_frame()
    primary = split_mod.choose_primary_roles(actors)
    primary_hash = split_mod._split_hash(primary)
    fallback = split_mod.choose_fallback_roles(actors, primary["train"][:2])
    output = tmp_path / "split_manifest.json"
    with pytest.raises(ValueError, match="--allow-new-split"):
        split_mod.write_manifest(
            output,
            manifest_path=tmp_path / "manifest.csv",
            manifest_sha256="0" * 64,
            actors=actors,
            neutral=neutral,
            roles=fallback,
            excluded=primary["train"][:2],
            primary_hash=primary_hash,
            allow_new_split=False,
        )
    payload = split_mod.write_manifest(
        output,
        manifest_path=tmp_path / "manifest.csv",
        manifest_sha256="0" * 64,
        actors=actors,
        neutral=neutral,
        roles=fallback,
        excluded=primary["train"][:2],
        primary_hash=primary_hash,
        allow_new_split=True,
    )
    assert payload["fallback_applied"] is True
    assert payload["split_hash"] != primary_hash
    assert json.loads(output.read_text(encoding="utf-8"))["split_hash"] == payload["split_hash"]
