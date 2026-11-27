"""Fetch the frozen GRID Phase 3 clips over HTTP range requests.

Only the 12 hash-ranked clips per talker in the frozen split are fetched; the
full 16.2 GB corpus is never downloaded.  Every member is decompressed locally
and checked against the central-directory size and CRC before it is written.

Outputs under ``data/raw/grid``:

* ``audio/<talker>/<stem>.wav``
* ``videos/<talker>/<stem>.mpg``
* ``media_manifest.csv``
* ``source_integrity.json``

The script is resumable: an existing file with the expected size and CRC is
kept; a mismatched file is refetched.

Usage:
    python scripts/data/fetch_grid_phase3.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voix.data.range_zip import RangeZip, open_range_zip  # noqa: E402

DOI = "10.5281/zenodo.3625687"
BASE_URL = "https://zenodo.org/api/records/3625687/files/{}/content"
AUDIO_ARCHIVE = "audio_25k.zip"
DEFAULT_INDEX = ROOT / "data" / "processed" / "grid_phase3" / "index.csv"
DEFAULT_SPLIT = ROOT / "data" / "processed" / "grid_phase3" / "split_manifest.json"
DEFAULT_RAW = ROOT / "data" / "raw" / "grid"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "grid_phase3"
EXPECTED_CLIPS = 33 * 12


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_crc32(path: Path) -> int:
    value = 0
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value = zlib.crc32(chunk, value)
    return value & 0xFFFFFFFF


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def load_inputs(index_path: Path, split_path: Path) -> tuple[pd.DataFrame, dict]:
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if split.get("status") != "frozen":
        raise ValueError(f"{split_path} is not a frozen split")
    if not split.get("split_hash"):
        raise ValueError(f"{split_path} has no split_hash")
    index = pd.read_csv(index_path, dtype=str)
    required = {
        "clip_id",
        "path",
        "audio_path",
        "speaker_id",
        "split",
        "gender",
        "split_role",
        "audio_member",
        "video_member",
        "audio_size",
        "video_size",
        "audio_crc",
        "video_crc",
    }
    missing = required.difference(index.columns)
    if missing:
        raise ValueError(f"{index_path} is missing columns: {sorted(missing)}")
    if len(index) != EXPECTED_CLIPS:
        raise ValueError(f"{index_path} has {len(index)} rows, expected {EXPECTED_CLIPS}")
    if index["clip_id"].duplicated().any():
        raise ValueError(f"{index_path} contains duplicate clip_ids")
    if index["speaker_id"].nunique() != 33:
        raise ValueError(f"{index_path} has {index['speaker_id'].nunique()} talkers, expected 33")
    counts = index.groupby("speaker_id").size()
    if not (counts == 12).all():
        raise ValueError(f"{index_path} does not have 12 clips per talker")
    return index, split


def _expected_int(value: str) -> int:
    return int(str(value))


def _expected_crc(value: str) -> int:
    return int(str(value), 16)


def _check_existing(path: Path, size: int, crc: int) -> bool:
    if not path.is_file():
        return False
    if path.stat().st_size != size:
        return False
    return file_crc32(path) == crc


def _write_member(
    archive: RangeZip,
    member: str,
    destination: Path,
    *,
    expected_size: int,
    expected_crc: int,
    attempts: int = 2,
) -> None:
    info = archive.getinfo(member)
    if info.file_size != expected_size:
        raise ValueError(
            f"plan size mismatch for {member}: archive={info.file_size} "
            f"plan={expected_size}"
        )
    if info.CRC != expected_crc:
        raise ValueError(
            f"plan CRC mismatch for {member}: archive={info.CRC:08x} "
            f"plan={expected_crc:08x}"
        )
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            payload = archive.read(info)
            if len(payload) != expected_size:
                raise ValueError(
                    f"read size mismatch for {member}: {len(payload)} != {expected_size}"
                )
            if zlib.crc32(payload) & 0xFFFFFFFF != expected_crc:
                raise ValueError(f"read CRC mismatch for {member}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            temporary.write_bytes(payload)
            temporary.replace(destination)
            return
        except Exception as exc:  # noqa: BLE001 - retry once, then fail loudly
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(1.0)
    raise RuntimeError(f"failed to fetch {member}: {last_error}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--talkers",
        nargs="*",
        default=None,
        help="Optional talker subset for a smoke test; the frozen run uses all 33.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Refetch files even if the CRC matches.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    index, split = load_inputs(args.index, args.split_manifest)
    if args.talkers:
        requested = {str(value) for value in args.talkers}
        unknown = requested.difference(index["speaker_id"].astype(str))
        if unknown:
            raise ValueError(f"unknown talkers: {sorted(unknown)}")
        index = index[index["speaker_id"].astype(str).isin(requested)].copy()
        if len(index) != len(requested) * 12:
            raise ValueError(f"subset has {len(index)} rows, expected {len(requested) * 12}")
    expected_clips = len(index)
    audio_root = args.raw_root / "audio"
    video_root = args.raw_root / "videos"
    args.output_dir.mkdir(parents=True, exist_ok=True)


    audio_url = BASE_URL.format(AUDIO_ARCHIVE)
    started = time.time()
    records: list[dict] = []
    failures: list[dict] = []
    fetch_count = 0
    skip_count = 0
    fetched_bytes = 0

    print("=" * 72)
    print("GRID Phase 3 frozen-clip fetch")
    print("=" * 72)
    print(f"Split hash: {split['split_hash']}")
    print(f"Clips: {len(index)} across {index['speaker_id'].nunique()} talkers")
    print(f"Audio archive: {audio_url}")
    print(f"Output: {audio_root} | {video_root}")

    by_speaker = {
        str(speaker): group.sort_values("clip_id").to_dict("records")
        for speaker, group in index.groupby("speaker_id", sort=True)
    }

    with open_range_zip(audio_url) as audio_zip:
        for number, (speaker, rows) in enumerate(
            sorted(by_speaker.items(), key=lambda item: int(item[0][1:])), start=1
        ):
            video_url = BASE_URL.format(f"{speaker}.zip")
            try:
                video_zip = open_range_zip(video_url)
            except Exception as exc:  # noqa: BLE001
                failures.append({"speaker_id": speaker, "reason": f"open_video:{exc}"})
                print(f"{speaker}: FAILED to open video archive: {exc}", flush=True)
                continue
            with video_zip:
                for row in rows:
                    clip_id = str(row["clip_id"])
                    stem = clip_id.split("_", 1)[1]
                    audio_dest = audio_root / speaker / f"{stem}.wav"
                    video_dest = video_root / speaker / f"{stem}.mpg"
                    audio_size = _expected_int(row["audio_size"])
                    video_size = _expected_int(row["video_size"])
                    audio_crc = _expected_crc(row["audio_crc"])
                    video_crc = _expected_crc(row["video_crc"])
                    try:
                        if args.overwrite or not _check_existing(
                            audio_dest, audio_size, audio_crc
                        ):
                            _write_member(
                                audio_zip,
                                str(row["audio_member"]),
                                audio_dest,
                                expected_size=audio_size,
                                expected_crc=audio_crc,
                            )
                            fetch_count += 1
                            fetched_bytes += audio_size
                        else:
                            skip_count += 1
                        if args.overwrite or not _check_existing(
                            video_dest, video_size, video_crc
                        ):
                            _write_member(
                                video_zip,
                                str(row["video_member"]),
                                video_dest,
                                expected_size=video_size,
                                expected_crc=video_crc,
                            )
                            fetch_count += 1
                            fetched_bytes += video_size
                        else:
                            skip_count += 1
                        records.append(
                            {
                                "clip_id": clip_id,
                                "speaker_id": speaker,
                                "split": str(row["split"]),
                                "split_role": str(row["split_role"]),
                                "gender": str(row["gender"]),
                                "audio_path": audio_dest.relative_to(args.raw_root).as_posix(),
                                "audio_bytes": audio_size,
                                "audio_crc32": f"{audio_crc:08x}",
                                "audio_sha256": sha256_file(audio_dest),
                                "video_path": video_dest.relative_to(args.raw_root).as_posix(),
                                "video_bytes": video_size,
                                "video_crc32": f"{video_crc:08x}",
                                "video_sha256": sha256_file(video_dest),
                                "audio_member": str(row["audio_member"]),
                                "video_member": str(row["video_member"]),
                                "audio_archive": AUDIO_ARCHIVE,
                                "video_archive": f"{speaker}.zip",
                            }
                        )
                    except Exception as exc:  # noqa: BLE001 - report and continue
                        failures.append({"speaker_id": speaker, "clip_id": clip_id, "reason": str(exc)})
                        print(f"{speaker}/{clip_id}: FAILED: {exc}", flush=True)

            elapsed = time.time() - started
            print(
                f"{speaker}: {len(rows)} clips | fetched={fetch_count} skipped={skip_count} "
                f"failures={len(failures)} | {elapsed/60:.1f} min",
                flush=True,
            )

    if len(records) != expected_clips:
        raise ValueError(
            f"fetched {len(records)} clips, expected {expected_clips}; "
            f"failures={len(failures)}"
        )

    manifest_path = args.raw_root / "media_manifest.csv"
    columns = [
        "clip_id",
        "speaker_id",
        "split",
        "split_role",
        "gender",
        "audio_path",
        "audio_bytes",
        "audio_crc32",
        "audio_sha256",
        "video_path",
        "video_bytes",
        "video_crc32",
        "video_sha256",
        "audio_member",
        "video_member",
        "audio_archive",
        "video_archive",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)

    integrity = {
        "schema_version": "voix.grid_phase3_source_integrity.v1",
        "corpus": "GRID",
        "doi": DOI,
        "license": "CC BY 4.0",
        "access_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "software_commit": git_commit(),
        "audio_archive": {
            "name": AUDIO_ARCHIVE,
            "url": audio_url,
        },
        "video_archives": [
            {"name": f"{speaker}.zip", "url": BASE_URL.format(f"{speaker}.zip")}
            for speaker in sorted(by_speaker, key=lambda value: int(value[1:]))
        ],
        "split_manifest": {
            "path": str(args.split_manifest),
            "sha256": sha256_file(args.split_manifest),
            "split_hash": split["split_hash"],
        },
        "index": {
            "path": str(args.index),
            "sha256": sha256_file(args.index),
        },
        "counts": {
            "clips": len(records),
            "talkers": len(by_speaker),
            "audio_files": len(records),
            "video_files": len(records),
            "new_or_refetched_members": fetch_count,
            "reused_members": skip_count,
            "subset": sorted(by_speaker, key=lambda value: int(value[1:]))
            if args.talkers
            else None,
            "failures": failures,
        },
        "bytes": {
            "audio": int(index["audio_size"].astype(int).sum()),
            "video": int(index["video_size"].astype(int).sum()),
            "total": int(index["audio_size"].astype(int).sum())
            + int(index["video_size"].astype(int).sum()),
            "downloaded_or_written_this_run": fetched_bytes,
        },
        "media_manifest": {
            "path": str(manifest_path),
            "sha256": sha256_file(manifest_path),
        },
    }
    integrity_path = args.output_dir / "source_integrity.json"
    temporary = integrity_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(integrity, indent=2), encoding="utf-8")
    temporary.replace(integrity_path)

    print("-" * 72)
    print(
        f"Fetched: {len(records)} clips | new/refetched={fetch_count} reused={skip_count} "
        f"failures={len(failures)} | {integrity['bytes']['total']/1e6:.1f} MB"
    )
    print(f"Manifest: {manifest_path}")
    print(f"Integrity: {integrity_path}")
    if failures:
        raise SystemExit(f"{len(failures)} clip failures; see source_integrity.json")


if __name__ == "__main__":
    main()
