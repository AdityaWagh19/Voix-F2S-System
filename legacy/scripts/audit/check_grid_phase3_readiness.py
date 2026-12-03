"""Run the GRID Phase 3 data-quality and encoder-sanity gates.

This is the GRID counterpart of ``check_crema_phase3_readiness.py``.  It
imports the frozen CREMA-D gate functions instead of re-implementing them, so
the section 5.4 thresholds and the section 6 S1-S5 checks are byte-for-byte the
pre-registered ones:

* at least 8 face clips, 6 stable clips (``frames_used >= 4``), median
  ``frames_used >= 4``;
* at least 8 style clips and odd/even split-half style cosine ``>= 0.70``;
* finite face, ``e_s``, and style features;
* ArcFace cosine to every demo face ``< 0.60``;
* S1-S5 unchanged.

GRID policy is stricter than the CREMA-D fallback: the split is frozen at
19/6/8, there is no re-ranking or talker substitution, and all 33 paired
talkers are required.  A failure for any talker is a NO_GO.  The 8 final
talkers are required because promotion needs at least eight held-out faces.

Before any gate runs, the canonical CFVN, CVAE, adapter, and scaler are checked
against ``configs/artifacts.yaml``; a path or hash mismatch is a hard error.
The fetch provenance and the style-target source hashes are also verified.

No audio is synthesized, no ECAPA model is used for selection, and no
perceptual or MOS claim follows from these proxies.

Usage:
    python scripts/audit/check_grid_phase3_readiness.py
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import h5py
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voix.utils.artifacts import load_manifest, verify_artifact  # noqa: E402

EXPECTED_SPLIT_HASH = (
    "7cbf9953249c20baa4149e4c9ccf9a69c887956c20364728dbad1a2f53df1312"
)
EXPECTED_ROLES: Dict[str, Sequence[str]] = {
    "train": (
        "s1",
        "s2",
        "s3",
        "s4",
        "s6",
        "s7",
        "s10",
        "s11",
        "s13",
        "s15",
        "s18",
        "s19",
        "s22",
        "s24",
        "s25",
        "s26",
        "s28",
        "s31",
        "s32",
    ),
    "selection": ("s8", "s12", "s17", "s20", "s23", "s34"),
    "test": ("s5", "s9", "s14", "s16", "s27", "s29", "s30", "s33"),
}
EXPECTED_GENDER_COUNTS = {
    "train": {"m": 10, "f": 9},
    "selection": {"m": 3, "f": 3},
    "test": {"m": 5, "f": 3},
}
EXPECTED_COUNTS = {
    "train": {"actors": 19, "clips": 228},
    "selection": {"actors": 6, "clips": 72},
    "test": {"actors": 8, "clips": 96},
}
EXPECTED_TALKERS = 33
EXPECTED_CLIPS = 396
CLIPS_PER_TALKER = 12
CANONICAL_ARTIFACTS = {
    "cfvn": "cfvn_v2",
    "cvae": "cvae_diversity",
    "adapter": "style_adapter",
    "scaler": "face_scaler_v2",
}

DEFAULT_FEATURES = ROOT / "data" / "processed" / "grid_phase3" / "features_v2.h5"
DEFAULT_INDEX = ROOT / "data" / "processed" / "grid_phase3" / "index.csv"
DEFAULT_SPLIT = ROOT / "data" / "processed" / "grid_phase3" / "split_manifest.json"
DEFAULT_TRACKED_SPLIT = ROOT / "results" / "audit" / "grid_phase3" / "split.json"
DEFAULT_STYLE = (
    ROOT / "data" / "processed" / "grid_phase3" / "style_targets_neutral.pt"
)
DEFAULT_SOURCE_INTEGRITY = (
    ROOT / "data" / "processed" / "grid_phase3" / "source_integrity.json"
)
DEFAULT_MEDIA_MANIFEST = ROOT / "data" / "raw" / "grid" / "media_manifest.csv"
DEFAULT_SCALER = ROOT / "data" / "processed" / "voxceleb2_v2" / "face_scaler_v2.pt"
DEFAULT_CFVN = ROOT / "results" / "checkpoints" / "cfvn_v2_best.pt"
DEFAULT_CVAE = ROOT / "checkpoints" / "cvae_cfvn_face192_latent128_diversity.pt"
DEFAULT_ADAPTER = ROOT / "checkpoints" / "style_adapter_cfvn_best.pt"
DEFAULT_FACE_REPORT = (
    ROOT / "results" / "audit" / "face_voice_diversity" / "face_voice_diversity.json"
)
DEFAULT_DEMO_CACHE = (
    ROOT / "results" / "audit" / "face_encoder_ceiling" / "demo_face_features.json"
)
DEFAULT_OUTPUT = ROOT / "results" / "audit" / "grid_phase3" / "readiness.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_crema_module():
    path = ROOT / "scripts" / "audit" / "check_crema_phase3_readiness.py"
    spec = importlib.util.spec_from_file_location("voix_crema_phase3_readiness", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _expected_roles() -> Dict[str, List[str]]:
    return {role: list(values) for role, values in EXPECTED_ROLES.items()}


def verify_frozen_split(manifest_path: Path, tracked_path: Path) -> dict:
    tracked = json.loads(tracked_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_roles = _expected_roles()
    for label, payload in (("tracked split", tracked), ("split manifest", manifest)):
        if payload.get("status") != "frozen":
            raise ValueError(f"{label} is not frozen")
        if str(payload.get("split_hash")) != EXPECTED_SPLIT_HASH:
            raise ValueError(
                f"{label} split hash is {payload.get('split_hash')}, "
                f"expected {EXPECTED_SPLIT_HASH}"
            )
        if payload.get("frozen_before_download") is not True:
            raise ValueError(f"{label} is not marked frozen before download")
        if payload.get("activation_approved") is not True:
            raise ValueError(f"{label} does not record activation approval")
        roles = {
            role: [str(value) for value in payload.get("roles", {}).get(role, [])]
            for role in ("train", "selection", "test")
        }
        if roles != expected_roles:
            raise ValueError(f"{label} roles do not match the frozen 19/6/8 lists")
        actor_gender = {
            str(row["actor_id"]): str(row["gender"])
            for row in payload.get("actors", [])
        }
        all_roles = set().union(*(set(values) for values in roles.values()))
        if set(actor_gender) != all_roles:
            raise ValueError(f"{label} actors do not match the role lists")
        for role, values in roles.items():
            counts = {"m": 0, "f": 0}
            for talker in values:
                gender = actor_gender[talker]
                if gender not in counts:
                    raise ValueError(f"{label} has unknown gender {gender!r}")
                counts[gender] += 1
            if counts != EXPECTED_GENDER_COUNTS[role]:
                raise ValueError(
                    f"{label} {role} gender counts are {counts}, "
                    f"expected {EXPECTED_GENDER_COUNTS[role]}"
                )
            recorded = payload.get("counts", {}).get(role, {})
            if int(recorded.get("actors", -1)) != EXPECTED_COUNTS[role]["actors"]:
                raise ValueError(f"{label} {role} actor count is inconsistent")
            if int(recorded.get("clips", -1)) != EXPECTED_COUNTS[role]["clips"]:
                raise ValueError(f"{label} {role} clip count is inconsistent")
    return manifest


def verify_grid_index(
    index: pd.DataFrame,
    split_payload: Mapping[str, Any],
    crema,
) -> Dict[str, Any]:
    crema.verify_index_against_split(index, split_payload)
    if len(index) != EXPECTED_CLIPS:
        raise ValueError(f"index has {len(index)} rows, expected {EXPECTED_CLIPS}")
    talkers = set(index["speaker_id"].astype(str))
    expected_talkers = set().union(
        *(set(map(str, split_payload["roles"][role])) for role in ("train", "selection", "test"))
    )
    if talkers != expected_talkers:
        raise ValueError(
            f"index talkers do not match the frozen split: "
            f"missing={sorted(expected_talkers - talkers)[:5]} "
            f"extra={sorted(talkers - expected_talkers)[:5]}"
        )
    counts = index.groupby("speaker_id").size()
    if not (counts == CLIPS_PER_TALKER).all():
        raise ValueError(
            f"index does not have {CLIPS_PER_TALKER} clips per talker: "
            f"{counts[counts != CLIPS_PER_TALKER].to_dict()}"
        )
    actor_gender = {
        str(row["actor_id"]): str(row["gender"])
        for row in split_payload["actors"]
    }
    mismatched = [
        str(row.clip_id)
        for row in index.itertuples()
        if str(row.gender) != actor_gender[str(row.speaker_id)]
    ]
    if mismatched:
        raise ValueError(
            f"index gender disagrees with the split for {len(mismatched)} clips, "
            f"e.g. {mismatched[:3]}"
        )
    return {
        "rows": len(index),
        "talkers": len(talkers),
        "clips_per_talker": CLIPS_PER_TALKER,
        "roles": {
            role: sorted(set(map(str, split_payload["roles"][role])))
            for role in ("train", "selection", "test")
        },
    }


def verify_source_integrity(
    path: Path,
    *,
    index_sha: str,
    split_sha: str,
    split_hash: str,
) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    counts = payload.get("counts", {})
    if int(counts.get("clips", -1)) != EXPECTED_CLIPS:
        raise ValueError(f"{path} records {counts.get('clips')} clips")
    if int(counts.get("talkers", -1)) != EXPECTED_TALKERS:
        raise ValueError(f"{path} records {counts.get('talkers')} talkers")
    if counts.get("failures"):
        raise ValueError(f"{path} records fetch failures: {counts['failures']}")
    if str(payload.get("split_manifest", {}).get("sha256", "")) != split_sha:
        raise ValueError(f"{path} was built from a different split manifest")
    if str(payload.get("split_manifest", {}).get("split_hash", "")) != split_hash:
        raise ValueError(f"{path} records a different split hash")
    if str(payload.get("index", {}).get("sha256", "")) != index_sha:
        raise ValueError(f"{path} was built from a different index")
    return payload


def verify_style_provenance(
    path: Path,
    *,
    index_sha: str,
    split_sha: str,
    split_hash: str,
) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if str(payload.get("corpus", "")) != "GRID":
        raise ValueError(f"{path} is not a GRID style artifact")
    if str(payload.get("source_manifest_sha256", "")) != index_sha:
        raise ValueError(f"{path} was built from a different index")
    if str(payload.get("split_hash", "")) != split_hash:
        raise ValueError(f"{path} was built with a different split hash")
    expected_source_hash = hashlib.sha256(
        (index_sha + "|" + split_sha + "|" + split_hash).encode("utf-8")
    ).hexdigest()
    if str(payload.get("source_hash", "")) != expected_source_hash:
        raise ValueError(f"{path} source_hash does not match the frozen inputs")
    return {
        "schema_version": str(payload.get("schema_version", "")),
        "corpus": str(payload.get("corpus", "")),
        "talkers": len(payload.get("speaker_ids", [])),
        "source_hash": expected_source_hash,
    }


def verify_canonical_artifacts(paths: Mapping[str, Path]) -> Dict[str, dict]:
    manifest = load_manifest()
    specs = {spec.id: spec for spec in manifest.artifacts}
    entries: Dict[str, dict] = {}
    for argument, artifact_id in CANONICAL_ARTIFACTS.items():
        spec = specs.get(artifact_id)
        if spec is None:
            raise ValueError(f"configs/artifacts.yaml has no {artifact_id!r} entry")
        actual_path = Path(paths[argument]).resolve()
        expected_path = (ROOT / spec.path).resolve()
        if actual_path != expected_path:
            raise ValueError(
                f"--{argument} is {actual_path}, but the canonical artifact is "
                f"{expected_path}"
            )
        entry = verify_artifact(spec, verify_hash=True)
        if not entry["ok"]:
            raise ValueError(
                f"canonical artifact {artifact_id} failed verification: "
                f"status={entry['status']} expected_sha256={spec.sha256} "
                f"actual_sha256={entry['actual_sha256']}"
            )
        entries[artifact_id] = entry
    return entries


def enforce_frozen_talker_policy(report: dict) -> dict:
    """Promote every frozen talker to required; GRID has no substitution."""
    records = {str(row["actor_id"]): row for row in report["actors"]}
    for row in report["actors"]:
        row["required"] = True
    failures = sorted(
        actor for actor, row in records.items() if not bool(row["pass"])
    )
    report["required_failures"] = failures
    report["report_only_failures"] = []
    report["policy"] = {
        "re_ranking_fallback": False,
        "required_talkers": EXPECTED_TALKERS,
        "on_required_talker_failure": (
            "NO_GO; no talker is substituted or re-ranked and the split hash "
            "and lists are not changed"
        ),
    }
    report["ok"] = not failures
    return report


def style_artifact_summary(
    style_targets: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    clip_counts = {
        talker: int(target["n_clips"]) for talker, target in style_targets.items()
    }
    reliabilities = {
        talker: float(target["reliability"])
        for talker, target in style_targets.items()
    }
    below = sorted(
        talker for talker, value in reliabilities.items() if not value >= 0.70
    )
    return {
        "talkers": len(style_targets),
        "clips_per_talker": clip_counts,
        "all_talkers_have_12_clips": all(
            value == CLIPS_PER_TALKER for value in clip_counts.values()
        ),
        "min_clips": min(clip_counts.values()) if clip_counts else 0,
        "min_split_half_cosine": (
            min(reliabilities.values()) if reliabilities else float("nan")
        ),
        "below_0_70": below,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--tracked-split", type=Path, default=DEFAULT_TRACKED_SPLIT)
    parser.add_argument("--style-targets", type=Path, default=DEFAULT_STYLE)
    parser.add_argument(
        "--source-integrity", type=Path, default=DEFAULT_SOURCE_INTEGRITY
    )
    parser.add_argument("--media-manifest", type=Path, default=DEFAULT_MEDIA_MANIFEST)
    parser.add_argument("--scaler", type=Path, default=DEFAULT_SCALER)
    parser.add_argument("--cfvn", type=Path, default=DEFAULT_CFVN)
    parser.add_argument("--cvae", type=Path, default=DEFAULT_CVAE)
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--demo-face-report", type=Path, default=DEFAULT_FACE_REPORT)
    parser.add_argument(
        "--demo-face-cache",
        type=Path,
        default=DEFAULT_DEMO_CACHE,
        help=(
            "Raw ArcFace features for the 19 demo faces, built by "
            "scripts/audit/compare_face_encoder_ceiling.py."
        ),
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for name in (
        "features",
        "index",
        "split_manifest",
        "tracked_split",
        "style_targets",
        "source_integrity",
        "media_manifest",
        "scaler",
        "cfvn",
        "cvae",
        "adapter",
        "demo_face_report",
        "demo_face_cache",
    ):
        path = getattr(args, name)
        if not Path(path).is_file():
            raise FileNotFoundError(f"--{name.replace('_', '-')} not found: {path}")
    device = (
        args.device
        if (args.device != "cuda" or torch.cuda.is_available())
        else "cpu"
    )

    crema = load_crema_module()
    canonical = verify_canonical_artifacts(
        {
            "cfvn": args.cfvn,
            "cvae": args.cvae,
            "adapter": args.adapter,
            "scaler": args.scaler,
        }
    )

    split_payload = crema.load_split_manifest(args.split_manifest)
    verify_frozen_split(args.split_manifest, args.tracked_split)
    index = pd.read_csv(args.index, dtype=str)
    index_summary = verify_grid_index(index, split_payload, crema)

    index_sha = sha256_file(args.index)
    split_sha = sha256_file(args.split_manifest)
    split_hash = str(split_payload["split_hash"])
    source_integrity = verify_source_integrity(
        args.source_integrity,
        index_sha=index_sha,
        split_sha=split_sha,
        split_hash=split_hash,
    )
    style_provenance = verify_style_provenance(
        args.style_targets,
        index_sha=index_sha,
        split_sha=split_sha,
        split_hash=split_hash,
    )

    dataset = crema.load_v2_dataset(
        args.features, args.index, face_key="face_features"
    )
    with h5py.File(args.features, "r") as store:
        clip_ids = [
            value.decode("utf-8") if isinstance(value, bytes) else str(value)
            for value in store["clip_ids"][:]
        ]
        quality = np.asarray(store["face_quality"][:], dtype=np.float32)
        arcface = np.asarray(store["arcface"][:], dtype=np.float32)
    if clip_ids != list(dataset.clip_ids):
        raise ValueError("HDF5 clip_ids and dataset row order disagree")
    if quality.shape[0] != len(dataset) or quality.shape[1] <= crema.FRAMES_USED_COLUMN:
        raise ValueError("face_quality is missing the frames_used column")
    if arcface.shape != (len(dataset), 512):
        raise ValueError(f"arcface has shape {arcface.shape}, expected (N, 512)")

    scaler = crema.validate_scaler_for_dataset(
        crema.load_scaler_payload(
            args.scaler,
            expected_dim=dataset.face_raw.shape[1],
            face_key="face_features",
        ),
        dataset,
        face_key="face_features",
        allow_external=True,
    )
    style_targets = crema.load_style_targets(args.style_targets, split_payload)
    expected_talkers = set().union(
        *(set(map(str, split_payload["roles"][role])) for role in ("train", "selection", "test"))
    )
    if set(style_targets) != expected_talkers:
        raise ValueError(
            "style targets do not cover the frozen 33 talkers: "
            f"missing={sorted(expected_talkers - set(style_targets))[:5]} "
            f"extra={sorted(set(style_targets) - expected_talkers)[:5]}"
        )
    missing_targets = sorted(
        set(map(str, dataset.speaker_ids)).difference(style_targets)
    )
    if missing_targets:
        raise ValueError(f"style targets are missing talkers: {missing_targets[:5]}")
    demo_arcface, demo_cache = crema.load_demo_arcface(
        args.demo_face_report, args.demo_face_cache
    )

    face = crema.normalize_face(dataset.face_raw, scaler)
    cfvn = crema.ContrastiveFaceVoiceNet.from_checkpoint(str(args.cfvn), device=device)
    cvae = crema.load_cvae(args.cvae, device)
    es = crema.serving_es(cfvn, cvae, face, device)

    quality_report, _ = crema.data_quality(
        dataset=dataset,
        quality=quality,
        arcface=arcface,
        es=es,
        style_targets=style_targets,
        split_payload=split_payload,
        demo_arcface=demo_arcface,
    )
    quality_report = enforce_frozen_talker_policy(quality_report)
    style_summary = style_artifact_summary(style_targets)

    sanity = None
    sanity_error = None
    if quality_report["ok"]:
        try:
            sanity = crema.sanity_check(
                dataset=dataset,
                scaler=scaler,
                style_targets=style_targets,
                split_payload=split_payload,
                cfvn_path=args.cfvn,
                cvae_path=args.cvae,
                adapter_path=args.adapter,
                device=device,
            )
        except Exception as exc:  # noqa: BLE001 - the report must record the block
            sanity_error = f"{type(exc).__name__}: {exc}"

    passed = bool(quality_report["ok"]) and bool(sanity and sanity["ok"])
    report = {
        "schema_version": "voix.grid_phase3_readiness.v1",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "level": "exploratory",
        "decision": "go" if passed else "no_go",
        "device": device,
        "corpus": {
            "name": "GRID audiovisual sentence corpus",
            "doi": "10.5281/zenodo.3625687",
            "license": "CC BY 4.0",
        },
        "artifacts": {
            "features": str(args.features),
            "features_sha256": sha256_file(args.features),
            "index": str(args.index),
            "index_sha256": index_sha,
            "split_manifest": str(args.split_manifest),
            "split_manifest_sha256": split_sha,
            "tracked_split": str(args.tracked_split),
            "tracked_split_sha256": sha256_file(args.tracked_split),
            "style_targets": str(args.style_targets),
            "style_targets_sha256": sha256_file(args.style_targets),
            "source_integrity": str(args.source_integrity),
            "source_integrity_sha256": sha256_file(args.source_integrity),
            "media_manifest": str(args.media_manifest),
            "media_manifest_sha256": sha256_file(args.media_manifest),
            "scaler": str(args.scaler),
            "scaler_sha256": sha256_file(args.scaler),
            "cfvn": str(args.cfvn),
            "cfvn_sha256": sha256_file(args.cfvn),
            "cvae": str(args.cvae),
            "cvae_sha256": sha256_file(args.cvae),
            "adapter": str(args.adapter),
            "adapter_sha256": sha256_file(args.adapter),
            "demo_face_report": str(args.demo_face_report),
            "demo_face_report_sha256": sha256_file(args.demo_face_report),
            "demo_face_cache": str(args.demo_face_cache),
            "demo_face_cache_sha256": sha256_file(args.demo_face_cache),
            "artifact_manifest_sha256": sha256_file(ROOT / "configs" / "artifacts.yaml"),
        },
        "canonical_artifacts": canonical,
        "split": {
            "hash": split_hash,
            "primary_hash": split_payload.get("primary_split_hash"),
            "frozen_before_download": bool(
                split_payload.get("frozen_before_download", False)
            ),
            "activation_approved": bool(
                split_payload.get("activation_approved", False)
            ),
            "roles": {
                role: list(map(str, split_payload["roles"][role]))
                for role in ("train", "selection", "test")
            },
            "counts": split_payload.get("counts"),
            "index": index_summary,
            "policy": {
                "re_ranking_fallback": False,
                "required_talkers": EXPECTED_TALKERS,
                "on_required_talker_failure": (
                    "NO_GO; no substitution or re-ranking"
                ),
                "training_authorized": False,
            },
        },
        "source_integrity": {
            "path": str(args.source_integrity),
            "counts": source_integrity.get("counts"),
            "bytes": source_integrity.get("bytes"),
            "fetched_at_utc": source_integrity.get("fetched_at_utc"),
            "software_commit": source_integrity.get("software_commit"),
        },
        "style_artifact": {
            **style_provenance,
            **style_summary,
        },
        "data_quality": quality_report,
        "sanity": sanity,
        "sanity_error": sanity_error,
        "limitations": [
            "This is a go/no-go screen, not a promotion gate.",
            "GRID is fixed-grammar read speech; its style diversity may be lower than CREMA-D.",
            "S2-S5 select and report the ridge on the same selection talkers.",
            "The demo-face ArcFace screen is a heuristic, not proof of identity disjointness.",
            "All 33 frozen talkers are required; there is no re-ranking or substitution.",
            "The canonical VoxCeleb2 scaler is applied to GRID without retuning.",
            "No audio is synthesized and no perceptual or MOS claim follows.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(args.output)

    print("=" * 72)
    print("GRID Phase 3 readiness")
    print("=" * 72)
    print(f"Split hash: {split_hash}")
    print(
        "Canonical artifacts: PASS | "
        + ", ".join(sorted(canonical))
    )
    print(
        f"Index: {index_summary['rows']} clips / {index_summary['talkers']} talkers | "
        f"{index_summary['clips_per_talker']} per talker"
    )
    print(
        f"Style artifact: {style_summary['talkers']} talkers | "
        f"min clips={style_summary['min_clips']} | "
        f"min split-half={style_summary['min_split_half_cosine']:.4f} | "
        f"all 12 clips={style_summary['all_talkers_have_12_clips']}"
    )
    print(
        f"Data quality: {'PASS' if quality_report['ok'] else 'FAIL'} | "
        f"required failures: {len(quality_report['required_failures'])}"
    )
    if quality_report["required_failures"]:
        print(f"  Failed: {', '.join(quality_report['required_failures'][:8])}")
    if sanity is None:
        print(f"Encoder sanity: SKIPPED ({sanity_error or 'data quality failed'})")
    else:
        for name, check in sanity["checks"].items():
            print(
                f"  {name}: {check['value']:.4f} ({check['threshold']}) "
                f"{'PASS' if check['pass'] else 'FAIL'}"
            )
        print(f"Encoder sanity: {'PASS' if sanity['ok'] else 'FAIL'}")
    print(f"Decision: {report['decision'].upper()}")
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
