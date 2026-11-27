"""Extract GRID talker-level StyleTTS2 style targets.

GRID has no emotion labels; the target is the mean frozen StyleTTS2 style vector
over the 12 hash-ranked clips in the frozen Phase 3 acquisition.  The artifact
uses the existing ``StyleTargetV2`` schema so the adapter trainer and the
readiness gate load it unchanged.

The odd/even split-half cosine is recorded per talker.  Talkers below the
frozen ``0.70`` reliability threshold are reported, not silently dropped.

Usage:
    python scripts/data/extract_style_targets_grid.py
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

from voix.training.data import train_selection_split_hash  # noqa: E402

SCHEMA_VERSION = "StyleTargetV2"
CORPUS = "GRID"
DOI = "10.5281/zenodo.3625687"
LICENSE = "CC BY 4.0"
MIN_STYLE_RELIABILITY = 0.70

DEFAULT_INDEX = ROOT / "data" / "processed" / "grid_phase3" / "index.csv"
DEFAULT_SPLIT = ROOT / "data" / "processed" / "grid_phase3" / "split_manifest.json"
DEFAULT_AUDIO = ROOT / "data" / "raw" / "grid" / "audio"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "grid_phase3" / "style_targets_neutral.pt"
DEFAULT_FAILURES = ROOT / "data" / "processed" / "grid_phase3" / "style_failures.csv"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_half_cosine(styles: Sequence[torch.Tensor]) -> float:
    """Cosine between the even-indexed and odd-indexed style means.

    This matches the frozen CREMA-D Phase 3 definition and is applied after
    sorting the talker's clips by ``clip_id``.
    """
    vectors = [torch.as_tensor(value, dtype=torch.float32).reshape(-1) for value in styles]
    if len(vectors) < 2:
        return float("nan")
    first = torch.stack(vectors[0::2]).mean(dim=0)
    second = torch.stack(vectors[1::2]).mean(dim=0)
    return float(F.cosine_similarity(first, second, dim=0, eps=1e-8))


def role_mapping(split_payload: dict) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for role, adapter_role in (
        ("train", "train"),
        ("selection", "val"),
        ("test", "test"),
    ):
        for talker in split_payload["roles"][role]:
            mapping[str(talker)] = adapter_role
    return mapping


def load_split(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "frozen":
        raise ValueError(f"{path} is not a frozen split")
    for role in ("train", "selection", "test"):
        if not payload.get("roles", {}).get(role):
            raise ValueError(f"{path} is missing the {role!r} role")
    computed = train_selection_split_hash(
        payload["roles"]["train"], payload["roles"]["selection"]
    )
    if computed != str(payload.get("split_hash")):
        raise ValueError(
            f"{path} split_hash is {payload.get('split_hash')}, recomputed {computed}"
        )
    return payload


def load_index(path: Path, split_payload: dict) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str)
    required = {"clip_id", "audio_path", "speaker_id", "split", "gender", "split_role"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    if frame["clip_id"].duplicated().any():
        raise ValueError(f"{path} contains duplicate clip ids")
    mapping = role_mapping(split_payload)
    unknown = set(frame["speaker_id"].astype(str)).difference(mapping)
    if unknown:
        raise ValueError(f"{path} contains talkers outside the split: {sorted(unknown)[:5]}")
    mismatched = [
        str(row.clip_id)
        for row in frame.itertuples()
        if str(row.split) != mapping[str(row.speaker_id)]
    ]
    if mismatched:
        raise ValueError(
            f"{path} adapter split disagrees with the split manifest for "
            f"{len(mismatched)} clips, e.g. {mismatched[:3]}"
        )
    return frame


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
    source_index: Path,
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
            "GRID frozen hash-ranked clips; frozen StyleTTS2 style_encoder + "
            f"predictor_encoder; mean of up to {clips_per_speaker} clips per talker"
        ),
        "schema_version": SCHEMA_VERSION,
        "corpus": CORPUS,
        "doi": DOI,
        "license": LICENSE,
        "source_manifest": str(source_index),
        "source_manifest_sha256": sha256_file(source_index),
        "source_split": str(source_split),
        "split_hash": str(split_hash),
        "source_hash": str(source_hash),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--audio-root", type=Path, default=DEFAULT_AUDIO)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--failures", type=Path, default=DEFAULT_FAILURES)
    parser.add_argument("--clips-per-speaker", type=int, default=12)
    parser.add_argument(
        "--limit-talkers",
        type=int,
        default=None,
        help="Optional smoke-run limit; writes the same artifact format.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Discard an existing output instead of resuming by talker id.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.clips_per_speaker < 1:
        raise ValueError("--clips-per-speaker must be at least 1")
    split_payload = load_split(args.split_manifest)
    frame = load_index(args.index, split_payload)
    rows = frame.sort_values(["speaker_id", "clip_id"])
    rows = rows.groupby("speaker_id", sort=True).head(int(args.clips_per_speaker))
    grouped = {
        str(talker): group.to_dict("records")
        for talker, group in rows.groupby("speaker_id", sort=True)
    }
    talker_order = sorted(grouped, key=lambda value: int(value[1:]))
    if args.limit_talkers is not None:
        talker_order = talker_order[: int(args.limit_talkers)]

    source_hash = hashlib.sha256(
        (
            sha256_file(args.index)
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
        previous_by_talker = {
            talker: index for index, talker in enumerate(speaker_ids)
        }
        kept = [
            previous_by_talker[talker]
            for talker in talker_order
            if talker in previous_by_talker
        ]
        if len(kept) != len(speaker_ids):
            print(
                f"Resuming {len(kept)} of {len(speaker_ids)} talkers; "
                "dropping talkers outside the current split"
            )
        styles = [styles[index] for index in kept]
        speaker_ids = [speaker_ids[index] for index in kept]
        clip_ids = [clip_ids[index] for index in kept]
        source_clip_ids = [source_clip_ids[index] for index in kept]
        n_clips = [n_clips[index] for index in kept]
        splits = [splits[index] for index in kept]
        genders = [genders[index] for index in kept]
        reliabilities = [reliabilities[index] for index in kept]
        existing = {talker: index for index, talker in enumerate(speaker_ids)}
        print(f"Resuming {len(existing)} talkers from {args.output}")

    pending = [talker for talker in talker_order if talker not in existing]
    if not pending:
        print("Nothing to do; all requested talkers are already present.")
        return

    print("=" * 72)
    print("GRID Phase 3 style-target extraction")
    print("=" * 72)
    print(f"Index: {args.index}")
    print(f"Split: {args.split_manifest} ({split_payload['split_hash']})")
    print(f"Audio root: {args.audio_root}")
    print(f"Output: {args.output}")
    print(
        f"Pending: {len(pending)} talkers / "
        f"{sum(len(grouped[talker]) for talker in pending)} clips "
        f"(up to {args.clips_per_speaker} per talker)"
    )

    from styletts2 import tts

    started = time.time()
    model = tts.StyleTTS2()
    print(f"StyleTTS2 loaded in {time.time() - started:.1f}s on {model.device}")
    failures: List[dict] = []
    processed = 0
    for number, talker in enumerate(pending, start=1):
        talker_styles: List[torch.Tensor] = []
        used_clips: List[str] = []
        first_row = grouped[talker][0]
        for row in grouped[talker]:
            clip_id = str(row["clip_id"])
            wav = args.audio_root / str(row["audio_path"])
            processed += 1
            if not wav.is_file():
                failures.append(
                    {
                        "speaker_id": talker,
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
                if not torch.isfinite(style).all():
                    raise ValueError("non-finite style vector")
            except Exception as exc:  # noqa: BLE001 - report the exact clip
                failures.append(
                    {
                        "speaker_id": talker,
                        "clip_id": clip_id,
                        "reason": f"style_failed:{type(exc).__name__}:{exc}",
                    }
                )
                continue
            talker_styles.append(style)
            used_clips.append(clip_id)

        if not talker_styles:
            failures.append(
                {"speaker_id": talker, "clip_id": "", "reason": "no_style_clips"}
            )
            continue
        styles.append(torch.stack(talker_styles).mean(dim=0))
        speaker_ids.append(talker)
        clip_ids.append(str(used_clips[0]))
        source_clip_ids.append(used_clips)
        n_clips.append(len(used_clips))
        splits.append(str(first_row["split"]))
        genders.append(str(first_row["gender"]))
        reliabilities.append(split_half_cosine(talker_styles))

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
                source_index=args.index,
                source_split=args.split_manifest,
                split_hash=str(split_payload["split_hash"]),
                source_hash=source_hash,
            )
            elapsed = time.time() - started
            rate = processed / max(elapsed, 1e-9)
            print(
                f"  {number}/{len(pending)} talkers | {processed} clips | "
                f"{rate:.2f} clips/s | saved"
            )

    if args.failures is not None:
        args.failures.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(failures).to_csv(args.failures, index=False)
    below = sum(1 for value in reliabilities if value < MIN_STYLE_RELIABILITY)
    print("-" * 72)
    print(
        f"Talkers: {len(speaker_ids)} | clips: {sum(n_clips)} | "
        f"failures: {len(failures)} | split-half < 0.70: {below}"
    )
    print(f"Saved: {args.output}")
    if not torch.isfinite(torch.stack(styles)).all():
        raise ValueError("style targets contain non-finite values")


if __name__ == "__main__":
    main()
