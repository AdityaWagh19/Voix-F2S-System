"""Extract CREMA-D actor-level StyleTTS2 style targets.

Phase 3 uses neutral speech only.  Each actor target is the mean of the frozen
StyleTTS2 style vectors over up to 12 curated ``AudioWAV`` clips.  The artifact
uses the existing ``StyleTargetV2`` schema so the adapter trainer can load it
unchanged.

The script also records the odd/even split-half cosine per actor.  The
readiness gate requires at least ``0.70``; this script does not silently drop
actors that miss it.

Usage:
    python scripts/data/extract_style_targets_crema.py \
        --manifest data/processed/crema_d_manifest.csv \
        --split-manifest data/processed/crema_d_phase3/split_manifest.json \
        --output data/processed/crema_d_phase3/style_targets_neutral.pt \
        --clips-per-speaker 12
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA_VERSION = "StyleTargetV2"
DEFAULT_MANIFEST = ROOT / "data" / "processed" / "crema_d_manifest.csv"
DEFAULT_SPLIT = (
    ROOT / "data" / "processed" / "crema_d_phase3" / "split_manifest.json"
)
DEFAULT_OUTPUT = (
    ROOT / "data" / "processed" / "crema_d_phase3" / "style_targets_neutral.pt"
)
DEFAULT_WAV_ROOT = ROOT / "data" / "raw" / "crema_d" / "AudioWAV"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_half_cosine(styles: Sequence[torch.Tensor]) -> float:
    """Cosine between the even-indexed and odd-indexed style means."""
    vectors = [torch.as_tensor(value, dtype=torch.float32).reshape(-1) for value in styles]
    if len(vectors) < 2:
        return float("nan")
    first = torch.stack(vectors[0::2]).mean(dim=0)
    second = torch.stack(vectors[1::2]).mean(dim=0)
    return float(F.cosine_similarity(first, second, dim=0, eps=1e-8))


def load_split(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    roles = payload.get("roles")
    if not isinstance(roles, dict):
        raise ValueError(f"{path} has no 'roles' mapping")
    for role in ("train", "selection", "test"):
        if role not in roles:
            raise ValueError(f"{path} is missing the {role!r} role")
    if not payload.get("split_hash"):
        raise ValueError(f"{path} has no split_hash")
    return payload


def role_mapping(split_payload: dict) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for role, adapter_role in (
        ("train", "train"),
        ("selection", "val"),
        ("test", "test"),
    ):
        for actor_id in split_payload["roles"][role]:
            mapping[str(actor_id)] = adapter_role
    return mapping


def load_neutral_rows(path: Path, actors: Dict[str, str]) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str)
    required = {"clip_id", "actor_id", "intended_emotion", "sex"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    neutral = frame[
        frame["intended_emotion"].astype(str).str.strip().str.lower() == "neutral"
    ].copy()
    neutral["actor_id"] = neutral["actor_id"].astype(str)
    neutral["clip_id"] = neutral["clip_id"].astype(str)
    neutral = neutral[neutral["actor_id"].isin(actors)].copy()
    if neutral.empty:
        raise ValueError(f"{path} has no neutral clips for the split actors")
    return neutral


def _gender(value: str) -> str:
    text = str(value).strip().lower()
    if text in {"male", "m"}:
        return "m"
    if text in {"female", "f"}:
        return "f"
    raise ValueError(f"unsupported CREMA-D sex value: {value!r}")


def _clip_path(row: dict, wav_root: Path) -> Path:
    declared = str(row.get("path") or "").strip()
    if declared:
        candidate = Path(declared)
        if candidate.is_file():
            return candidate
        if not candidate.is_absolute():
            candidate = ROOT / candidate
            if candidate.is_file():
                return candidate
    return wav_root / f"{row['clip_id']}.wav"


def save_artifact(
    output: Path,
    *,
    styles: List[torch.Tensor],
    speaker_ids: List[str],
    clip_ids: List[str],
    source_clip_ids: List[List[str]],
    n_clips: List[int],
    splits: List[str],
    genders: List[str],
    split_half_cosines: List[float],
    clips_per_speaker: int,
    source_manifest: Path,
    source_split: Path,
    split_hash: str,
    source_hash: str,
) -> None:
    payload = {
        "style": torch.stack(styles).float(),
        "speaker_ids": [str(value) for value in speaker_ids],
        "clip_ids": [str(value) for value in clip_ids],
        "source_clip_ids": [[str(clip) for clip in row] for row in source_clip_ids],
        "n_clips": [int(value) for value in n_clips],
        "split": [str(value) for value in splits],
        "gender": [str(value) for value in genders],
        "split_half_cosine": [float(value) for value in split_half_cosines],
        "clips_per_speaker": int(clips_per_speaker),
        "source": (
            "CREMA-D curated AudioWAV neutral clips; frozen StyleTTS2 "
            f"style_encoder + predictor_encoder; mean of up to "
            f"{clips_per_speaker} clips per actor"
        ),
        "schema_version": SCHEMA_VERSION,
        "source_manifest": str(source_manifest),
        "source_manifest_sha256": sha256_file(source_manifest),
        "source_split": str(source_split),
        "split_hash": str(split_hash),
        "source_hash": str(source_hash),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(output)


def _load_existing(
    output: Path,
    *,
    clips_per_speaker: int,
    split_hash: str,
) -> dict | None:
    if not output.exists():
        return None
    payload = torch.load(output, map_location="cpu", weights_only=False)
    if str(payload.get("schema_version", "")) != SCHEMA_VERSION:
        raise ValueError(f"{output} is not a {SCHEMA_VERSION} artifact")
    if int(payload.get("clips_per_speaker", -1)) != clips_per_speaker:
        raise ValueError(
            f"{output} was built with clips_per_speaker="
            f"{payload.get('clips_per_speaker')}, not {clips_per_speaker}"
        )
    if str(payload.get("split_hash", "")) != split_hash:
        raise ValueError(
            f"{output} was built with split hash {payload.get('split_hash')}, "
            f"not {split_hash}"
        )
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--wav-root", type=Path, default=DEFAULT_WAV_ROOT)
    parser.add_argument("--clips-per-speaker", type=int, default=12)
    parser.add_argument(
        "--limit-actors",
        type=int,
        default=None,
        help="Optional smoke-run limit; writes the same artifact format.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Discard an existing output instead of resuming by actor id.",
    )
    parser.add_argument(
        "--failures",
        type=Path,
        default=None,
        help="Optional CSV path for per-clip extraction failures.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.clips_per_speaker < 1:
        raise ValueError("--clips-per-speaker must be at least 1")
    split_payload = load_split(args.split_manifest)
    actors = role_mapping(split_payload)
    neutral = load_neutral_rows(args.manifest, actors)

    rows = neutral.sort_values(["actor_id", "clip_id"])
    rows = rows.groupby("actor_id", sort=True).head(int(args.clips_per_speaker))
    grouped = {
        str(actor): group.to_dict("records")
        for actor, group in rows.groupby("actor_id", sort=True)
    }
    actor_order = sorted(grouped)
    if args.limit_actors is not None:
        actor_order = actor_order[: int(args.limit_actors)]

    source_hash = hashlib.sha256(
        (
            sha256_file(args.manifest)
            + "|"
            + sha256_file(args.split_manifest)
            + "|"
            + str(split_payload["split_hash"])
        ).encode("utf-8")
    ).hexdigest()

    styles: List[torch.Tensor] = []
    speaker_ids: List[str] = []
    clip_ids: List[str] = []
    source_clip_ids: List[List[str]] = []
    n_clips: List[int] = []
    splits: List[str] = []
    genders: List[str] = []
    reliabilities: List[float] = []
    existing: Dict[str, int] = {}
    previous = None if args.overwrite else _load_existing(
        args.output,
        clips_per_speaker=args.clips_per_speaker,
        split_hash=str(split_payload["split_hash"]),
    )
    if previous is not None:
        styles = [tensor.float() for tensor in previous["style"]]
        speaker_ids = [str(value) for value in previous["speaker_ids"]]
        clip_ids = [str(value) for value in previous["clip_ids"]]
        source_clip_ids = [
            [str(clip) for clip in row]
            for row in previous.get("source_clip_ids", [])
        ]
        n_clips = [int(value) for value in previous.get("n_clips", [])]
        splits = [str(value) for value in previous["split"]]
        genders = [str(value) for value in previous["gender"]]
        reliabilities = [
            float(value)
            for value in previous.get(
                "split_half_cosine", [float("nan")] * len(styles)
            )
        ]
        previous_by_actor = {
            actor: index for index, actor in enumerate(speaker_ids)
        }
        kept = []
        for actor in actor_order:
            if actor in previous_by_actor:
                kept.append(previous_by_actor[actor])
        if len(kept) != len(speaker_ids):
            print(
                f"Resuming {len(kept)} of {len(speaker_ids)} actors; "
                "dropping actors outside the current split"
            )
        styles = [styles[index] for index in kept]
        speaker_ids = [speaker_ids[index] for index in kept]
        clip_ids = [clip_ids[index] for index in kept]
        source_clip_ids = [source_clip_ids[index] for index in kept]
        n_clips = [n_clips[index] for index in kept]
        splits = [splits[index] for index in kept]
        genders = [genders[index] for index in kept]
        reliabilities = [reliabilities[index] for index in kept]
        existing = {actor: index for index, actor in enumerate(speaker_ids)}
        print(f"Resuming {len(existing)} actors from {args.output}")

    pending = [actor for actor in actor_order if actor not in existing]
    if not pending:
        print("Nothing to do; all requested actors are already present.")
        return

    print("=" * 72)
    print("CREMA-D Phase 3 style-target extraction")
    print("=" * 72)
    print(f"Manifest: {args.manifest}")
    print(f"Split: {args.split_manifest} ({split_payload['split_hash']})")
    print(f"WAV root: {args.wav_root}")
    print(f"Output: {args.output}")
    print(
        f"Pending: {len(pending)} actors / "
        f"{sum(len(grouped[actor]) for actor in pending)} clips "
        f"(up to {args.clips_per_speaker} per actor)"
    )

    from styletts2 import tts

    started = time.time()
    model = tts.StyleTTS2()
    print(f"StyleTTS2 loaded in {time.time() - started:.1f}s on {model.device}")
    failures: List[dict] = []
    processed = 0
    for number, actor in enumerate(pending, start=1):
        actor_styles: List[torch.Tensor] = []
        used_clips: List[str] = []
        first_row = grouped[actor][0]
        for row in grouped[actor]:
            clip_id = str(row["clip_id"])
            wav = _clip_path(row, args.wav_root)
            processed += 1
            if not wav.is_file():
                failures.append(
                    {
                        "actor_id": actor,
                        "clip_id": clip_id,
                        "reason": f"missing_wav:{wav}",
                    }
                )
                continue
            try:
                with torch.no_grad():
                    style = model.compute_style(str(wav))
                style = style.detach().cpu().float().reshape(-1)
                if style.numel() != 256:
                    raise ValueError(f"expected 256-D style, got {style.numel()}")
            except Exception as exc:  # noqa: BLE001 - report the exact clip
                failures.append(
                    {
                        "actor_id": actor,
                        "clip_id": clip_id,
                        "reason": f"style_failed:{type(exc).__name__}:{exc}",
                    }
                )
                continue
            actor_styles.append(style)
            used_clips.append(clip_id)

        if not actor_styles:
            failures.append(
                {"actor_id": actor, "clip_id": "", "reason": "no_style_clips"}
            )
            continue
        styles.append(torch.stack(actor_styles).mean(dim=0))
        speaker_ids.append(actor)
        clip_ids.append(str(used_clips[0]))
        source_clip_ids.append(used_clips)
        n_clips.append(len(used_clips))
        splits.append(actors[actor])
        genders.append(_gender(str(first_row["sex"])))
        reliabilities.append(split_half_cosine(actor_styles))

        if number % 5 == 0 or number == len(pending):
            save_artifact(
                args.output,
                styles=styles,
                speaker_ids=speaker_ids,
                clip_ids=clip_ids,
                source_clip_ids=source_clip_ids,
                n_clips=n_clips,
                splits=splits,
                genders=genders,
                split_half_cosines=reliabilities,
                clips_per_speaker=args.clips_per_speaker,
                source_manifest=args.manifest,
                source_split=args.split_manifest,
                split_hash=str(split_payload["split_hash"]),
                source_hash=source_hash,
            )
            elapsed = time.time() - started
            rate = processed / max(elapsed, 1e-9)
            print(
                f"  {number}/{len(pending)} actors | {processed} clips | "
                f"{rate:.2f} clips/s | saved"
            )

    if args.failures is not None:
        args.failures.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(failures).to_csv(args.failures, index=False)
    below = sum(1 for value in reliabilities if value < 0.70)
    print("-" * 72)
    print(
        f"Actors: {len(speaker_ids)} | clips: {sum(n_clips)} | "
        f"failures: {len(failures)} | split-half < 0.70: {below}"
    )
    print(f"Saved: {args.output}")
    if not torch.isfinite(torch.stack(styles)).all():
        raise ValueError("style targets contain non-finite values")


if __name__ == "__main__":
    main()
