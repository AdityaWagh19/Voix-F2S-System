"""Build the frozen CREMA-D Phase 3 ``provenance.json`` record.

This is the artifact-contract step in
``docs/IDENTITY_PHASE3_PREREGISTRATION.md`` section 5.3.  It does not train,
synthesize, or evaluate anything.  It reads the artifacts that already exist and
fails closed when a hash, split, or coverage check disagrees.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import h5py
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voix.training.data import train_selection_split_hash  # noqa: E402

DEFAULT_OUTPUT = ROOT / "data" / "processed" / "crema_d_phase3" / "provenance.json"

FROZEN_SPLIT_HASH = (
    "ff0326e5689b3c82618f1f89ce96a8c40fa6a046196547b5578400bba9af7e9d"
)
EXPECTED_MEDIA_FILES = 1_087
EXPECTED_MEDIA_BYTES = 337_337_472
CANONICAL_ARTIFACTS = (
    "cfvn_v2",
    "cvae_diversity",
    "style_adapter",
    "face_scaler_v2",
    "ecapa_evaluation",
)
PROVENANCE_SCHEMA = "voix.crema_phase3_provenance.v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def git_dirty() -> bool:
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return bool(status.strip())


def load_split(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    roles = {
        "train": [str(v) for v in payload["roles"]["train"]],
        "selection": [str(v) for v in payload["roles"]["selection"]],
    }
    computed = train_selection_split_hash(roles["train"], roles["selection"])
    recorded = str(payload["split_hash"])
    if computed != recorded:
        raise ValueError(
            f"split hash mismatch: recorded {recorded}, computed {computed}"
        )
    if recorded != FROZEN_SPLIT_HASH:
        raise ValueError(
            f"split hash {recorded} does not match the frozen Phase 3 hash "
            f"{FROZEN_SPLIT_HASH}"
        )
    if int(payload["counts"]["train"]["actors"]) != len(roles["train"]):
        raise ValueError("split manifest train actor count disagrees with roles")
    return payload


def load_media_manifest(path: Path) -> dict[str, int]:
    sizes: dict[str, int] = {}
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rel = str(row["path"])
            sizes[rel] = int(row["size_bytes"])
    return sizes


def load_failure_summary(path: Path) -> dict:
    if not path.exists():
        return {"path": str(path), "rows": 0, "reasons": {}, "speakers": 0}
    clips: set[str] = set()
    speakers: set[str] = set()
    reasons: Counter[str] = Counter()
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            clips.add(str(row["clip_id"]))
            speakers.add(str(row["speaker_id"]))
            reasons[str(row["reason"]).split(":", 1)[0]] += 1
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "rows": len(clips),
        "speakers": len(speakers),
        "reasons": dict(sorted(reasons.items())),
    }


def _decode(value: object) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def load_features(path: Path) -> dict:
    with h5py.File(path, "r") as store:
        clip_ids = [_decode(value) for value in store["clip_ids"][:]]
        speakers = [_decode(value) for value in store["speaker_ids"][:]]
        row_count = int(store["face_features"].shape[0])
        config_raw = store.attrs.get("extraction_config")
    if config_raw is None:
        config = None
    elif isinstance(config_raw, bytes):
        config = json.loads(config_raw.decode("utf-8"))
    else:
        config = json.loads(str(config_raw))
    if row_count != len(clip_ids) or row_count != len(speakers):
        raise ValueError("HDF5 feature row count disagrees with stored ids")
    if len(set(clip_ids)) != len(clip_ids):
        raise ValueError("HDF5 contains duplicate clip ids")
    return {
        "rows": row_count,
        "speakers": len(set(speakers)),
        "extraction_config": config,
    }


def load_style_targets(path: Path, expected_split_hash: str) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    recorded = str(payload.get("split_hash", ""))
    if recorded != expected_split_hash:
        raise ValueError(
            f"style targets were built for split {recorded}, expected "
            f"{expected_split_hash}"
        )
    speakers = [str(value) for value in payload["speaker_ids"]]
    if len(set(speakers)) != len(speakers):
        raise ValueError("style targets contain duplicate speakers")
    split_half = [float(value) for value in payload.get("split_half_cosine", [])]
    return {
        "rows": len(speakers),
        "clips_per_speaker": int(payload.get("clips_per_speaker", -1)),
        "min_split_half_cosine": min(split_half) if split_half else None,
        "median_split_half_cosine": (
            sorted(split_half)[len(split_half) // 2] if split_half else None
        ),
        "schema_version": str(payload.get("schema_version", "")),
    }


def load_canonical_artifacts(manifest_path: Path) -> dict[str, dict]:
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    by_id = {str(item["id"]): item for item in manifest.get("artifacts", [])}
    missing = [artifact_id for artifact_id in CANONICAL_ARTIFACTS if artifact_id not in by_id]
    if missing:
        raise ValueError(f"artifacts.yaml is missing {missing}")
    records: dict[str, dict] = {}
    for artifact_id in CANONICAL_ARTIFACTS:
        item = by_id[artifact_id]
        path = ROOT / str(item["path"])
        if not path.exists():
            raise FileNotFoundError(f"canonical artifact missing: {path}")
        actual = sha256_file(path)
        declared = str(item.get("sha256", ""))
        if declared and actual != declared:
            raise ValueError(
                f"{artifact_id} SHA-256 mismatch: manifest {declared}, file {actual}"
            )
        records[artifact_id] = {
            "path": str(item["path"]),
            "sha256": actual,
            "sha256_matches_manifest": bool(declared) and actual == declared,
            "license": item.get("license"),
            "source": item.get("source"),
        }
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT / "data" / "processed" / "crema_d_phase3",
        help="Phase 3 processed-data directory",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "configs" / "artifacts.yaml")
    args = parser.parse_args()

    root = args.root
    required = [
        "index.csv",
        "split_manifest.json",
        "source_integrity.json",
        "fetched_media_sha256.csv",
        "features_v2.h5",
        "style_targets_neutral.pt",
    ]
    missing = [name for name in required if not (root / name).exists()]
    if missing:
        raise FileNotFoundError(f"Phase 3 artifacts missing: {missing}")

    integrity = json.loads((root / "source_integrity.json").read_text(encoding="utf-8"))
    if not integrity.get("access_form_date"):
        raise ValueError("source_integrity.json has no access_form_date")

    split = load_split(root / "split_manifest.json")
    roles = {role: [str(v) for v in split["roles"][role]] for role in ("train", "selection")}
    frozen_hash = str(split["split_hash"])

    media = load_media_manifest(root / "fetched_media_sha256.csv")
    if len(media) != EXPECTED_MEDIA_FILES:
        raise ValueError(f"media manifest has {len(media)} files, expected {EXPECTED_MEDIA_FILES}")
    if sum(media.values()) != EXPECTED_MEDIA_BYTES:
        raise ValueError("media manifest byte total disagrees with the frozen total")
    if sha256_file(root / "fetched_media_sha256.csv") != integrity.get(
        "fetched_media_manifest_sha256"
    ):
        raise ValueError("fetched_media_sha256.csv hash disagrees with source_integrity.json")

    index_rows = 0
    index_clips: set[str] = set()
    index_speakers: set[str] = set()
    with (root / "index.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            index_rows += 1
            index_clips.add(str(row["clip_id"]))
            index_speakers.add(str(row["speaker_id"]))

    features = load_features(root / "features_v2.h5")
    if features["extraction_config"] is None:
        raise ValueError("features_v2.h5 has no extraction_config")
    if int(features["extraction_config"].get("min_audio_sec", -1)) != 1.0:
        raise ValueError("features_v2.h5 was not extracted with min_audio_sec=1.0")

    failures = load_failure_summary(root / "extraction_failures.csv")
    with h5py.File(root / "features_v2.h5", "r") as store:
        extracted = {_decode(value) for value in store["clip_ids"][:]}
    failure_clips = set()
    if (root / "extraction_failures.csv").exists():
        with (root / "extraction_failures.csv").open(newline="", encoding="utf-8") as handle:
            failure_clips = {str(row["clip_id"]) for row in csv.DictReader(handle)}
    if extracted & failure_clips:
        raise ValueError("a clip is both extracted and recorded as a failure")
    if extracted | failure_clips != index_clips:
        raise ValueError("extracted + failed clips do not cover the extraction index")

    style = load_style_targets(root / "style_targets_neutral.pt", frozen_hash)
    style_speakers = set(
        str(value)
        for value in torch.load(
            root / "style_targets_neutral.pt", map_location="cpu", weights_only=False
        )["speaker_ids"]
    )
    all_actors = (
        set(roles["train"])
        | set(roles["selection"])
        | set(str(value) for value in split["roles"]["test"])
    )
    if not style_speakers <= all_actors:
        raise ValueError("style targets contain actors outside the frozen split")

    payload = {
        "schema_version": PROVENANCE_SCHEMA,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "dataset": "CREMA-D",
        "role": "Phase 3 paired face/voice identity supervision and evaluation",
        "license": {
            "name": "ODbL 1.0 / DbCL 1.0",
            "path": integrity.get("license_path"),
            "sha256": integrity.get("license_sha256"),
            "readme_sha256": integrity.get("readme_sha256"),
            "terms": (
                "Research use under ODbL/DbCL; no commercial clearance is "
                "implied. VoxCeleb2 and other dependency terms still apply."
            ),
        },
        "access": {
            "form_url": integrity.get("access_form_url"),
            "submitted": bool(integrity.get("access_form_submitted")),
            "date": integrity.get("access_form_date"),
        },
        "source": {
            "repository": "https://github.com/CheyneyComputerScience/CREMA-D",
            "neutral_video_files": len(media),
            "neutral_video_bytes": sum(media.values()),
            "non_neutral_videos_fetched": int(integrity.get("videoflash_non_neutral_files", -1)),
            "audio_mp3_checkout": bool(integrity.get("audio_mp3_present")),
            "media_manifest": str(root / "fetched_media_sha256.csv"),
            "media_manifest_sha256": sha256_file(root / "fetched_media_sha256.csv"),
            "lfs_object_note": (
                "Neutral .flv blobs were fetched from the CREMA-D LFS store and "
                "materialized; non-neutral blobs were not checked out."
            ),
        },
        "split": {
            "manifest": str(root / "split_manifest.json"),
            "sha256": sha256_file(root / "split_manifest.json"),
            "split_hash": frozen_hash,
            "frozen_hash_matches": frozen_hash == FROZEN_SPLIT_HASH,
            "fallback_applied": bool(split.get("fallback_applied", False)),
            "counts": split.get("counts"),
        },
        "extraction": {
            "index": str(root / "index.csv"),
            "index_sha256": sha256_file(root / "index.csv"),
            "index_rows": index_rows,
            "index_speakers": len(index_speakers),
            "features": str(root / "features_v2.h5"),
            "features_sha256": sha256_file(root / "features_v2.h5"),
            "features_rows": features["rows"],
            "features_speakers": features["speakers"],
            "extraction_config": features["extraction_config"],
            "failures": failures,
            "failures_note": (
                "The 2.5 s VoxCeleb2 audio floor rejected 602 clips; those "
                "failures are preserved in extraction_failures_min_audio_2.5.csv."
            ),
        },
        "style_targets": {
            "path": str(root / "style_targets_neutral.pt"),
            "sha256": sha256_file(root / "style_targets_neutral.pt"),
            **style,
        },
        "canonical_artifacts": load_canonical_artifacts(args.artifacts),
        "software": {
            "commit": git_commit(),
            "working_tree_dirty": git_dirty(),
        },
        "limitations": [
            "This record documents data provenance only; it is not a gate result.",
            "The canonical VoxCeleb2 scaler is applied to CREMA-D without retuning.",
            "The access form was submitted, but no institutional review is claimed.",
            "No raw media, face crops, or biometric vectors are committed.",
        ],
    }

    if payload["source"]["non_neutral_videos_fetched"] != 0:
        raise ValueError("non-neutral CREMA-D videos were fetched")
    if payload["source"]["audio_mp3_checkout"]:
        raise ValueError("AudioMP3 was checked out; the pre-registration forbids it")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(args.output)
    print(f"Wrote {args.output}")
    print(
        f"  split {frozen_hash[:12]} | features {features['rows']} rows / "
        f"{features['speakers']} actors | failures {failures['rows']}"
    )
    print(
        f"  style {style['rows']} actors | min split-half cosine "
        f"{style['min_split_half_cosine']}"
    )


if __name__ == "__main__":
    main()
