"""Build the frozen CREMA-D Phase 3 identity split and extraction index.

This is step 2 of ``docs/IDENTITY_PHASE3_PREREGISTRATION.md``.  The primary
split is deterministic and gender-stratified:

* rank official-train actors by ``sha256("voix-phase3-v1|<actor_id>")``;
* take the first 32 male and 25 female actors as training identities;
* assign the remaining 9 male and 7 female actors to selection;
* keep official val/test actors as report-only ``test`` rows.

The script also writes the extraction index consumed by
``scripts/data/extract_voxceleb2_v2.py``.  Every row is a curated neutral clip.
The index path is relative to ``data/raw/crema_d`` and points at
``VideoFlash/<clip_id>.flv``.

If actors are excluded by the data-quality gate, pass them with
``--exclude-actors``.  The fallback re-ranks the remaining official-train
actors, applies ``floor(0.78 * n_eligible_g)`` per gender, requires at least 44
training and 12 selection identities, and refuses to overwrite the primary
manifest silently.

Usage:
    python scripts/data/build_crema_phase3_split.py \
        --manifest data/processed/crema_d_manifest.csv \
        --output data/processed/crema_d_phase3/split_manifest.json \
        --index-output data/processed/crema_d_phase3/index.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voix.training.data import train_selection_split_hash  # noqa: E402

SCHEMA_VERSION = "voix.crema_phase3_split.v1"
SPLIT_SEED = "voix-phase3-v1"
PRIMARY_TRAIN_MALE = 32
PRIMARY_TRAIN_FEMALE = 25
FALLBACK_TRAIN_FRACTION = 0.78
MIN_TRAIN_ACTORS = 44
MIN_SELECTION_ACTORS = 12
EXPECTED_PRIMARY_HASH = (
    "ff0326e5689b3c82618f1f89ce96a8c40fa6a046196547b5578400bba9af7e9d"
)
DEFAULT_MANIFEST = ROOT / "data" / "processed" / "crema_d_manifest.csv"
DEFAULT_OUTPUT = (
    ROOT / "data" / "processed" / "crema_d_phase3" / "split_manifest.json"
)
DEFAULT_INDEX = ROOT / "data" / "processed" / "crema_d_phase3" / "index.csv"
DEFAULT_VIDEOS = ROOT / "data" / "raw" / "crema_d"

REQUIRED_COLUMNS = {
    "clip_id",
    "actor_id",
    "intended_emotion",
    "split",
    "sex",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def actor_sort_key(actor_id: str) -> str:
    """Deterministic gender-stratified ranking key."""
    return hashlib.sha256(f"{SPLIT_SEED}|{actor_id}".encode("utf-8")).hexdigest()


def normalize_gender(value: str) -> str:
    text = str(value).strip().lower()
    if text in {"male", "m"}:
        return "m"
    if text in {"female", "f"}:
        return "f"
    raise ValueError(f"unsupported CREMA-D sex value: {value!r}")


def load_neutral_manifest_from_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate a curated manifest frame and keep only neutral clips."""
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"manifest is missing columns: {sorted(missing)}")
    frame = frame.copy()
    frame["clip_id"] = frame["clip_id"].astype(str)
    frame["actor_id"] = frame["actor_id"].astype(str)
    frame["gender"] = frame["sex"].map(normalize_gender)
    frame["official_split"] = frame["split"].astype(str)
    if frame["clip_id"].duplicated().any():
        raise ValueError("manifest contains duplicate clip_id rows")
    neutral = frame[
        frame["intended_emotion"].astype(str).str.strip().str.lower() == "neutral"
    ].copy()
    if neutral.empty:
        raise ValueError("manifest contains no neutral clips")
    return neutral


def load_neutral_manifest(path: Path) -> pd.DataFrame:
    """Load the curated manifest and keep only neutral clips."""
    return load_neutral_manifest_from_frame(pd.read_csv(path, dtype=str))


def actor_table(neutral: pd.DataFrame) -> pd.DataFrame:
    """One row per actor with gender and official split."""
    table = (
        neutral.groupby("actor_id", sort=True)
        .agg(gender=("gender", "first"), official_split=("official_split", "first"))
        .reset_index()
    )
    if table["actor_id"].duplicated().any():
        raise ValueError("actor table contains duplicate actors")
    for actor_id, group in neutral.groupby("actor_id"):
        if group["gender"].nunique() != 1:
            raise ValueError(f"actor {actor_id} has inconsistent gender labels")
        if group["official_split"].nunique() != 1:
            raise ValueError(f"actor {actor_id} has inconsistent official splits")
    return table


def choose_primary_roles(actors: pd.DataFrame) -> dict[str, list[str]]:
    """Return actor-id lists for train/selection/test roles."""
    official_train = actors[actors["official_split"] == "train"]
    counts = official_train["gender"].value_counts().to_dict()
    if counts.get("m", 0) < PRIMARY_TRAIN_MALE + 1:
        raise ValueError(
            f"official train has only {counts.get('m', 0)} male actors; "
            f"need at least {PRIMARY_TRAIN_MALE + 1}"
        )
    if counts.get("f", 0) < PRIMARY_TRAIN_FEMALE + 1:
        raise ValueError(
            f"official train has only {counts.get('f', 0)} female actors; "
            f"need at least {PRIMARY_TRAIN_FEMALE + 1}"
        )

    train: list[str] = []
    selection: list[str] = []
    for gender, train_count in (
        ("m", PRIMARY_TRAIN_MALE),
        ("f", PRIMARY_TRAIN_FEMALE),
    ):
        ranked = sorted(
            official_train.loc[official_train["gender"] == gender, "actor_id"],
            key=actor_sort_key,
        )
        train.extend(ranked[:train_count])
        selection.extend(ranked[train_count:])

    test = actors[actors["official_split"].isin(["val", "test"])]["actor_id"].tolist()
    for role, values in (("train", train), ("selection", selection), ("test", test)):
        if len(set(values)) != len(values):
            raise ValueError(f"duplicate actors in {role}")
    if set(train) & set(selection) or set(train) & set(test) or set(selection) & set(test):
        raise ValueError("actor overlap between split roles")
    return {
        "train": sorted(train),
        "selection": sorted(selection),
        "test": sorted(test),
    }


def choose_fallback_roles(
    actors: pd.DataFrame,
    excluded: Iterable[str],
) -> dict[str, list[str]]:
    """Re-rank surviving official-train actors after quality exclusions."""
    excluded_set = {str(value) for value in excluded}
    unknown = excluded_set.difference(actors["actor_id"].astype(str))
    if unknown:
        raise ValueError(f"excluded actors are not in the manifest: {sorted(unknown)}")

    surviving = actors[
        (actors["official_split"] == "train")
        & (~actors["actor_id"].astype(str).isin(excluded_set))
    ]
    train: list[str] = []
    selection: list[str] = []
    for gender in ("m", "f"):
        ranked = sorted(
            surviving.loc[surviving["gender"] == gender, "actor_id"],
            key=actor_sort_key,
        )
        train_count = math.floor(FALLBACK_TRAIN_FRACTION * len(ranked))
        train.extend(ranked[:train_count])
        selection.extend(ranked[train_count:])
    if len(train) < MIN_TRAIN_ACTORS:
        raise ValueError(
            f"fallback has {len(train)} training identities; "
            f"need at least {MIN_TRAIN_ACTORS}. Abort to GRID."
        )
    if len(selection) < MIN_SELECTION_ACTORS:
        raise ValueError(
            f"fallback has {len(selection)} selection identities; "
            f"need at least {MIN_SELECTION_ACTORS}. Abort to GRID."
        )
    test = actors[actors["official_split"].isin(["val", "test"])]["actor_id"].tolist()
    return {
        "train": sorted(train),
        "selection": sorted(selection),
        "test": sorted(test),
    }


def adapter_role(role: str) -> str:
    return {"train": "train", "selection": "val", "test": "test"}[role]


def role_by_actor(roles: Mapping[str, Sequence[str]]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for role in ("train", "selection", "test"):
        for actor_id in roles[role]:
            mapping[str(actor_id)] = role
    return mapping


def build_index(
    neutral: pd.DataFrame,
    roles: Mapping[str, Sequence[str]],
    *,
    videos_root: Path,
) -> pd.DataFrame:
    """One neutral-clip row per actor in the frozen split."""
    mapping = role_by_actor(roles)
    rows = neutral[neutral["actor_id"].astype(str).isin(mapping)].copy()
    rows["split_role"] = rows["actor_id"].astype(str).map(mapping)
    rows["split"] = rows["split_role"].map(adapter_role)
    rows["path"] = rows["clip_id"].map(
        lambda clip_id: (Path("VideoFlash") / f"{clip_id}.flv").as_posix()
    )
    rows = rows.sort_values(["actor_id", "clip_id"]).reset_index(drop=True)
    columns = [
        "clip_id",
        "path",
        "speaker_id",
        "split",
        "gender",
        "official_split",
        "split_role",
        "intended_emotion",
        "intensity",
        "duration_sec",
    ]
    rows["speaker_id"] = rows["actor_id"].astype(str)
    for column in columns:
        if column not in rows.columns:
            rows[column] = ""
    return rows[columns]


def split_counts(
    actors: pd.DataFrame,
    neutral: pd.DataFrame,
    roles: Mapping[str, Sequence[str]],
) -> dict:
    table = actors.set_index("actor_id")
    counts: dict[str, dict[str, int]] = {}
    for role, ids in roles.items():
        gender = [str(table.loc[actor_id, "gender"]) for actor_id in ids]
        clips = int(
            neutral[neutral["actor_id"].astype(str).isin(set(map(str, ids)))].shape[0]
        )
        counts[role] = {
            "actors": len(ids),
            "male": gender.count("m"),
            "female": gender.count("f"),
            "neutral_clips": clips,
        }
    return counts


def _split_hash(roles: Mapping[str, Sequence[str]]) -> str:
    return train_selection_split_hash(roles["train"], roles["selection"])


def _actor_records(
    actors: pd.DataFrame,
    roles: Mapping[str, Sequence[str]],
) -> list[dict]:
    table = actors.set_index("actor_id")
    mapping = role_by_actor(roles)
    records = []
    for actor_id in sorted(mapping):
        role = mapping[actor_id]
        records.append(
            {
                "actor_id": actor_id,
                "gender": str(table.loc[actor_id, "gender"]),
                "official_split": str(table.loc[actor_id, "official_split"]),
                "split_role": role,
                "adapter_role": adapter_role(role),
            }
        )
    return records


def write_manifest(
    path: Path,
    *,
    manifest_path: Path,
    manifest_sha256: str,
    actors: pd.DataFrame,
    neutral: pd.DataFrame,
    roles: Mapping[str, Sequence[str]],
    excluded: Sequence[str],
    primary_hash: str,
    allow_new_split: bool,
) -> dict:
    current_hash = _split_hash(roles)
    fallback = bool(excluded)
    if fallback:
        if not allow_new_split:
            raise ValueError(
                "the fallback split changes the pre-registered hash; pass "
                "--allow-new-split and record the exclusion list"
            )
        if current_hash == primary_hash:
            raise ValueError(
                "exclusions were supplied but the resulting split hash is "
                "unchanged; refusing to write an ambiguous fallback"
            )
    elif current_hash != primary_hash:
        raise ValueError(
            f"primary split hash {current_hash} does not match the frozen "
            f"hash {primary_hash}"
        )

    payload = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "seed": SPLIT_SEED,
        "source_manifest": str(manifest_path),
        "source_manifest_sha256": manifest_sha256,
        "primary_split_hash": primary_hash,
        "split_hash": current_hash,
        "fallback_applied": fallback,
        "excluded_actors": sorted(str(value) for value in excluded),
        "roles": {role: sorted(map(str, ids)) for role, ids in roles.items()},
        "counts": split_counts(actors, neutral, roles),
        "actors": _actor_records(actors, roles),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--index-output", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--videos-root", type=Path, default=DEFAULT_VIDEOS)
    parser.add_argument(
        "--expected-hash",
        default=EXPECTED_PRIMARY_HASH,
        help="Frozen primary split hash. The primary run fails closed on mismatch.",
    )
    parser.add_argument(
        "--exclude-actors",
        nargs="*",
        default=[],
        help="Actor ids that failed the data-quality gate (fallback mode).",
    )
    parser.add_argument(
        "--exclude-actors-file",
        type=Path,
        default=None,
        help="JSON list or newline-separated actor ids to exclude.",
    )
    parser.add_argument(
        "--allow-new-split",
        action="store_true",
        help="Required when exclusions produce a split hash different from the primary hash.",
    )
    return parser.parse_args()


def _read_exclusions(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        values = json.loads(text)
        return [str(value) for value in values]
    return [line.strip() for line in text.splitlines() if line.strip()]


def main() -> None:
    args = parse_args()
    if not args.manifest.is_file():
        raise FileNotFoundError(f"manifest not found: {args.manifest}")

    neutral = load_neutral_manifest(args.manifest)
    actors = actor_table(neutral)
    excluded = list(args.exclude_actors)
    if args.exclude_actors_file is not None:
        excluded.extend(_read_exclusions(args.exclude_actors_file))
    excluded = sorted(set(excluded))

    primary_roles = choose_primary_roles(actors)
    roles = (
        choose_fallback_roles(actors, excluded) if excluded else primary_roles
    )
    primary_hash = _split_hash(primary_roles)
    if primary_hash != args.expected_hash:
        raise ValueError(
            f"computed primary split hash {primary_hash} does not match "
            f"--expected-hash {args.expected_hash}"
        )

    # Preserve the primary manifest whenever a fallback is written.
    primary_path = args.output.with_name(
        f"{args.output.stem}.primary{args.output.suffix}"
    )
    if excluded and not primary_path.exists():
        write_manifest(
            primary_path,
            manifest_path=args.manifest,
            manifest_sha256=sha256_file(args.manifest),
            actors=actors,
            neutral=neutral,
            roles=primary_roles,
            excluded=[],
            primary_hash=args.expected_hash,
            allow_new_split=False,
        )

    payload = write_manifest(
        args.output,
        manifest_path=args.manifest,
        manifest_sha256=sha256_file(args.manifest),
        actors=actors,
        neutral=neutral,
        roles=roles,
        excluded=excluded,
        primary_hash=args.expected_hash,
        allow_new_split=args.allow_new_split,
    )
    index = build_index(neutral, roles, videos_root=args.videos_root)
    args.index_output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.index_output.with_suffix(args.index_output.suffix + ".tmp")
    index.to_csv(temporary, index=False)
    temporary.replace(args.index_output)

    print("=" * 72)
    print("CREMA-D Phase 3 split")
    print("=" * 72)
    print(f"Manifest: {args.manifest} ({len(neutral):,} neutral clips)")
    print(f"Actors: {len(actors)} | fallback={payload['fallback_applied']}")
    print(f"Split hash: {payload['split_hash']}")
    if payload["fallback_applied"]:
        print(f"Primary hash: {payload['primary_split_hash']}")
    for role, counts in payload["counts"].items():
        print(
            f"  {role:9s}: {counts['actors']:2d} actors "
            f"({counts['male']}M/{counts['female']}F), "
            f"{counts['neutral_clips']} neutral clips"
        )
    print(f"Index: {args.index_output} ({len(index):,} rows)")
    print(f"Manifest output: {args.output}")


if __name__ == "__main__":
    main()
