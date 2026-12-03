"""Freeze the GRID Phase 3 identity split and extraction index.

This is the GRID counterpart of ``build_crema_phase3_split.py``.  The split is
fixed by section 9 of ``docs/IDENTITY_PHASE3_PREREGISTRATION.md``:

* 19 training talkers: first 10 male and first 9 female in hash order;
* 6 selection talkers: next 3 male and next 3 female in hash order;
* 8 final-reporting talkers: the remaining 5 male and 3 female.

Talker 21 has no video and is excluded.  Genders come from the GRID thesis
Table 3.3, cross-checked against the official corpus examples and an
independent source; the soft face classifier is not used for the split.

The acquisition plan (``acquisition_plan_hash.json``) must already exist and
contain exactly the same 33 talkers with 12 hash-ranked clips each.  The script
fails closed if the recomputed split hash does not match the hash recorded in
the feasibility probe.

Usage:
    python scripts/data/build_grid_phase3_split.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voix.training.data import train_selection_split_hash  # noqa: E402

SCHEMA_VERSION = "voix.grid_phase3_split.v1"
SPLIT_SEED = "voix-phase3-grid-v1"
EXPECTED_SPLIT_HASH = "7cbf9953249c20baa4149e4c9ccf9a69c887956c20364728dbad1a2f53df1312"
CLIP_SEED = "voix-phase3-grid-clips-v1"
CLIPS_PER_TALKER = 12

MALE_TALKERS = (1, 2, 3, 5, 6, 8, 9, 10, 12, 13, 14, 17, 19, 26, 27, 28, 30, 32)
FEMALE_TALKERS = (4, 7, 11, 15, 16, 18, 20, 21, 22, 23, 24, 25, 29, 31, 33, 34)
VIDEO_MISSING = (21,)

DEFAULT_PLAN = ROOT / "data" / "processed" / "grid_phase3" / "acquisition_plan_hash.json"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "grid_phase3" / "split_manifest.json"
DEFAULT_INDEX = ROOT / "data" / "processed" / "grid_phase3" / "index.csv"
DEFAULT_TRACKED = ROOT / "results" / "audit" / "grid_phase3" / "split.json"

GENDER_SOURCES = [
    "GRID thesis Table 3.3",
    "official GRID page examples (s2 male, s23 female)",
    "arXiv 1708.01204 (S1-S3 male, S4 female)",
    "probe face classifier agreement for s1, s19, s4",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def rank_talkers(talkers: list[int]) -> list[str]:
    return [
        f"s{number}"
        for number in sorted(
            talkers,
            key=lambda number: sha256_text(f"{SPLIT_SEED}|s{number}"),
        )
    ]


def choose_roles() -> dict[str, list[str]]:
    male = rank_talkers(list(MALE_TALKERS))
    female = rank_talkers([n for n in FEMALE_TALKERS if n not in VIDEO_MISSING])
    if len(male) != 18 or len(female) != 15:
        raise ValueError(
            f"expected 18 male and 15 video-female talkers, got "
            f"{len(male)} male and {len(female)} female"
        )
    roles = {
        "train": male[:10] + female[:9],
        "selection": male[10:13] + female[9:12],
        "test": male[13:] + female[12:],
    }
    roles = {role: sorted(values, key=lambda value: int(value[1:])) for role, values in roles.items()}
    overlap = set(roles["train"]) & set(roles["selection"])
    overlap |= set(roles["train"]) & set(roles["test"])
    overlap |= set(roles["selection"]) & set(roles["test"])
    if overlap:
        raise ValueError(f"talkers overlap between roles: {sorted(overlap)}")
    return roles


def role_mapping(roles: dict[str, list[str]]) -> dict[str, str]:
    return {
        talker: role
        for role in ("train", "selection", "test")
        for talker in roles[role]
    }


def adapter_role(role: str) -> str:
    return {"train": "train", "selection": "val", "test": "test"}[role]


def gender_of(talker: str) -> str:
    number = int(talker[1:])
    if number in MALE_TALKERS:
        return "m"
    if number in FEMALE_TALKERS:
        return "f"
    raise ValueError(f"unknown GRID talker {talker}")


def counts(roles: dict[str, list[str]]) -> dict[str, dict[str, int]]:
    result = {}
    for role, talkers in roles.items():
        result[role] = {
            "actors": len(talkers),
            "male": sum(gender_of(talker) == "m" for talker in talkers),
            "female": sum(gender_of(talker) == "f" for talker in talkers),
            "clips": len(talkers) * CLIPS_PER_TALKER,
        }
    return result


def load_plan(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("clip_seed") != CLIP_SEED:
        raise ValueError(f"{path} clip_seed is {payload.get('clip_seed')!r}, expected {CLIP_SEED!r}")
    if int(payload.get("clips_per_talker", -1)) != CLIPS_PER_TALKER:
        raise ValueError(f"{path} clips_per_talker is not {CLIPS_PER_TALKER}")
    talkers = {str(entry["talker"]): entry for entry in payload.get("talkers", [])}
    expected = {f"s{n}" for n in range(1, 35) if n not in VIDEO_MISSING}
    if set(talkers) != expected:
        missing = sorted(expected.difference(talkers))
        extra = sorted(set(talkers).difference(expected))
        raise ValueError(f"{path} talkers mismatch; missing={missing}, extra={extra}")
    for talker, entry in talkers.items():
        if int(entry.get("n_matched", 0)) != 1000:
            raise ValueError(f"{talker} has {entry.get('n_matched')} matched clips, expected 1000")
        clips = entry.get("clips", [])
        if len(clips) != CLIPS_PER_TALKER:
            raise ValueError(f"{talker} has {len(clips)} clips, expected {CLIPS_PER_TALKER}")
        if len({clip["clip_id"] for clip in clips}) != CLIPS_PER_TALKER:
            raise ValueError(f"{talker} has duplicate clip ids")
    return payload


def build_index(plan: dict, roles: dict[str, list[str]]) -> pd.DataFrame:
    mapping = role_mapping(roles)
    talkers = {str(entry["talker"]): entry for entry in plan["talkers"]}
    rows = []
    for talker in sorted(mapping, key=lambda value: int(value[1:])):
        role = mapping[talker]
        for clip in talkers[talker]["clips"]:
            rows.append(
                {
                    "clip_id": str(clip["clip_id"]),
                    "path": f"{talker}/{clip['clip_id'].split('_', 1)[1]}.mpg",
                    "audio_path": f"{talker}/{clip['clip_id'].split('_', 1)[1]}.wav",
                    "speaker_id": talker,
                    "split": adapter_role(role),
                    "gender": gender_of(talker),
                    "split_role": role,
                    "audio_member": str(clip["audio_member"]),
                    "video_member": str(clip["video_member"]),
                    "audio_size": int(clip["audio_size"]),
                    "video_size": int(clip["video_size"]),
                    "audio_crc": str(clip["audio_crc"]),
                    "video_crc": str(clip["video_crc"]),
                }
            )
    frame = pd.DataFrame(rows).sort_values(["speaker_id", "clip_id"]).reset_index(drop=True)
    if frame["clip_id"].duplicated().any():
        raise ValueError("index contains duplicate clip ids")
    if len(frame) != 33 * CLIPS_PER_TALKER:
        raise ValueError(f"index has {len(frame)} rows, expected {33 * CLIPS_PER_TALKER}")
    return frame


def build_manifest(
    *,
    plan_path: Path,
    roles: dict[str, list[str]],
    primary_hash: str,
) -> dict:
    role_by_talker = role_mapping(roles)
    actors = [
        {
            "actor_id": talker,
            "gender": gender_of(talker),
            "split_role": role,
            "adapter_role": adapter_role(role),
        }
        for talker, role in sorted(role_by_talker.items(), key=lambda item: int(item[0][1:]))
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "frozen",
        "corpus": "GRID",
        "doi": "10.5281/zenodo.3625687",
        "license": "CC BY 4.0",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "frozen_before_download": True,
        "activation_approved": True,
        "split_seed": SPLIT_SEED,
        "ranking": "sha256('voix-phase3-grid-v1|<talker_id>') hex ascending within each gender stratum",
        "primary_split_hash": primary_hash,
        "split_hash": train_selection_split_hash(roles["train"], roles["selection"]),
        "hash_definition": "sha256('|'.join(sorted(train)) + '||' + '|'.join(sorted(selection)))",
        "roles": roles,
        "counts": counts(roles),
        "actors": actors,
        "gender_mapping": {
            "male": [f"s{n}" for n in MALE_TALKERS],
            "female": [f"s{n}" for n in FEMALE_TALKERS],
            "video_missing": [f"s{n}" for n in VIDEO_MISSING],
            "sources": GENDER_SOURCES,
        },
        "clip_plan": {
            "path": str(plan_path),
            "sha256": sha256_file(plan_path),
            "clip_seed": CLIP_SEED,
            "clips_per_talker": CLIPS_PER_TALKER,
            "selection_rule": (
                "Within each talker, rank the 1,000 audio/video-matched stems by "
                "sha256('voix-phase3-grid-clips-v1|<talker>|<stem>') hex ascending "
                "and take the first 12."
            ),
        },
        "policy": {
            "re_ranking_fallback": False,
            "on_required_actor_failure": (
                "Stop with NO_GO. No GRID talker is substituted or re-ranked; "
                "the split hash and lists are not changed after download."
            ),
            "training_authorized": False,
        },
    }


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--index-output", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--tracked-output", type=Path, default=DEFAULT_TRACKED)
    parser.add_argument(
        "--expected-hash",
        default=EXPECTED_SPLIT_HASH,
        help="Frozen split hash recorded in the feasibility report.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.plan.is_file():
        raise FileNotFoundError(f"acquisition plan not found: {args.plan}")
    plan = load_plan(args.plan)
    roles = choose_roles()
    computed = train_selection_split_hash(roles["train"], roles["selection"])
    if computed != args.expected_hash:
        raise ValueError(
            f"computed split hash {computed} does not match --expected-hash "
            f"{args.expected_hash}"
        )
    manifest = build_manifest(
        plan_path=args.plan,
        roles=roles,
        primary_hash=args.expected_hash,
    )
    index = build_index(plan, roles)
    text = json.dumps(manifest, indent=2)
    write_atomic(args.output, text)
    write_atomic(args.tracked_output, text)
    args.index_output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.index_output.with_suffix(args.index_output.suffix + ".tmp")
    index.to_csv(temporary, index=False)
    temporary.replace(args.index_output)

    print("=" * 72)
    print("GRID Phase 3 frozen split")
    print("=" * 72)
    print(f"Split hash: {manifest['split_hash']}")
    for role, record in manifest["counts"].items():
        print(
            f"  {role:9s}: {record['actors']:2d} talkers "
            f"({record['male']}M/{record['female']}F), {record['clips']} clips"
        )
    print(f"Manifest: {args.output}")
    print(f"Tracked:  {args.tracked_output}")
    print(f"Index:    {args.index_output} ({len(index)} rows)")


if __name__ == "__main__":
    main()
