"""Generate the VOIX demo voiceover with ElevenLabs.

Reads ``scripts/demo/voiceover_manifest.json`` and produces one MP3 per clip
plus a JSON alignment map.  The per-character timings come from ElevenLabs'
``with-timestamps`` endpoint, so the edit can place every word exactly.

Setup::

    Copy-Item .env.example .env   # then paste ELEVENLABS_API_KEY=...

Usage::

    python scripts/demo/generate_voiceover.py                 # all clips
    python scripts/demo/generate_voiceover.py --only 06_take_one
    python scripts/demo/generate_voiceover.py --force         # re-render all
    python scripts/demo/generate_voiceover.py --list-voices

The script never prints the API key and never writes it anywhere except .env.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "scripts" / "demo" / "voiceover_manifest.json"
DEFAULT_OUT = ROOT / "results" / "demo" / "voiceover"
API = "https://api.elevenlabs.io"


def _fail(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(1)


def _load_key() -> str:
    load_dotenv(ROOT / ".env")
    key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    if not key:
        _fail("ELEVENLABS_API_KEY is not set. Copy .env.example to .env and add your key.")
    return key


def _request_with_retry(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    attempts: int = 4,
    **kwargs: Any,
) -> httpx.Response:
    last: Optional[httpx.Response] = None
    for attempt in range(1, attempts + 1):
        response = client.request(method, url, **kwargs)
        if response.status_code not in (429, 500, 502, 503, 504):
            return response
        last = response
        wait = min(2 ** attempt, 30)
        print(f"  retry {attempt}/{attempts - 1} in {wait}s (HTTP {response.status_code})")
        time.sleep(wait)
    assert last is not None
    return last


def _explain(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail", {})
        if isinstance(detail, dict):
            return f"{detail.get('code', 'error')}: {detail.get('message', '')}".strip()
        return str(detail)
    except Exception:  # noqa: BLE001 - best-effort error text
        return response.text[:300]


def list_voices(key: str) -> None:
    with httpx.Client(timeout=30) as client:
        response = client.get(f"{API}/v1/voices", headers={"xi-api-key": key})
    if response.status_code != 200:
        _fail(f"could not list voices (HTTP {response.status_code}): {_explain(response)}")
    for voice in response.json().get("voices", []):
        labels = voice.get("labels") or {}
        print(
            f"{voice.get('voice_id')}  {voice.get('name')}"
            f"  [{labels.get('accent')}/{labels.get('gender')}/{labels.get('age')}]"
        )


def render_clip(
    client: httpx.Client,
    key: str,
    clip: Dict[str, Any],
    cfg: Dict[str, Any],
    out_dir: Path,
    force: bool,
) -> Dict[str, Any]:
    clip_id = clip["id"]
    audio_path = out_dir / f"{clip_id}.mp3"
    align_path = out_dir / f"{clip_id}.json"

    if audio_path.is_file() and align_path.is_file() and not force:
        alignment = json.loads(align_path.read_text(encoding="utf-8"))
        duration = alignment.get("duration_s", 0.0)
        print(f"  {clip_id}: cached ({duration:.2f}s, {len(clip['text'])} chars)")
        return {
            "id": clip_id,
            "audio": str(audio_path),
            "alignment": str(align_path),
            "chars": len(clip["text"]),
            "duration_s": duration,
            "cached": True,
        }

    payload: Dict[str, Any] = {
        "text": clip["text"],
        "model_id": cfg.get("model_id", "eleven_multilingual_v2"),
        "voice_settings": cfg.get("voice_settings", {}),
    }
    params = {"output_format": cfg.get("output_format", "mp3_44100_128")}
    url = f"{API}/v1/text-to-speech/{cfg['voice_id']}/with-timestamps"

    response = _request_with_retry(
        client,
        "POST",
        url,
        headers={"xi-api-key": key, "accept": "application/json", "content-type": "application/json"},
        params=params,
        json=payload,
    )
    if response.status_code != 200:
        _fail(f"{clip_id}: HTTP {response.status_code} — {_explain(response)}")

    body = response.json()
    audio = base64.b64decode(body["audio_base64"])
    alignment = body.get("normalized_alignment") or body.get("alignment") or {}
    starts = alignment.get("character_start_times_seconds") or []
    ends = alignment.get("character_end_times_seconds") or []
    duration = float(ends[-1]) if ends else 0.0

    audio_path.write_bytes(audio)
    record = {
        "id": clip_id,
        "text": clip["text"],
        "duration_s": round(duration, 3),
        "characters": alignment.get("characters", ""),
        "character_start_times_seconds": starts,
        "character_end_times_seconds": ends,
    }
    align_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"  {clip_id}: {duration:.2f}s, {len(audio)} bytes, {len(clip['text'])} chars")
    return {
        "id": clip_id,
        "audio": str(audio_path),
        "alignment": str(align_path),
        "chars": len(clip["text"]),
        "duration_s": round(duration, 3),
        "cached": False,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the VOIX demo voiceover.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--voice-id", default=None, help="Override the manifest voice id.")
    parser.add_argument("--only", action="append", default=None, help="Render only these clip ids.")
    parser.add_argument("--force", action="store_true", help="Re-render even if a clip exists.")
    parser.add_argument("--list-voices", action="store_true", help="List account voices and exit.")
    args = parser.parse_args(argv)

    key = _load_key()
    if args.list_voices:
        list_voices(key)
        return 0

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    cfg = dict(manifest)
    if args.voice_id:
        cfg["voice_id"] = args.voice_id
    if not cfg.get("voice_id"):
        _fail("no voice_id in the manifest and --voice-id was not given.")

    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    clips = manifest["clips"]
    if args.only:
        wanted = set(args.only)
        clips = [clip for clip in clips if clip["id"] in wanted]
        if not clips:
            _fail(f"no clips matched --only {sorted(wanted)}")

    print(f"voice: {cfg.get('voice_name', cfg['voice_id'])} ({cfg['voice_id']})")
    print(f"model: {cfg.get('model_id')}  clips: {len(clips)}  out: {out_dir}")

    results: List[Dict[str, Any]] = []
    with httpx.Client(timeout=120) as client:
        for clip in clips:
            results.append(render_clip(client, key, clip, cfg, out_dir, args.force))

    total_chars = sum(item["chars"] for item in results)
    total_duration = sum(item["duration_s"] for item in results)
    report = {
        "voice_id": cfg["voice_id"],
        "voice_name": cfg.get("voice_name", ""),
        "model_id": cfg.get("model_id"),
        "voice_settings": cfg.get("voice_settings", {}),
        "clips": results,
        "total_characters": total_chars,
        "total_duration_s": round(total_duration, 3),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"total: {total_duration:.2f}s across {len(results)} clips, {total_chars} characters")
    print(f"report: {out_dir / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
