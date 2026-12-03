"""End-to-end smoke test for a running VOIX HTTP API.

The script uses only the standard library.  It creates one job per supplied
face image, polls until the job is terminal, downloads every WAV candidate,
checks the 24 kHz mono format, and deletes the job unless ``--keep-jobs`` is
set.

Example::

    python scripts/demo/check_api.py ^
      --base-url http://127.0.0.1:8000 ^
      --api-key change-me ^
      --image path\\to\\male.jpg ^
      --image path\\to\\female.jpg ^
      --num-voices 1 --temperature 0
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TERMINAL = {"succeeded", "failed", "cancelled"}


def _request(
    method: str,
    url: str,
    *,
    headers: Optional[Dict[str, str]] = None,
    data: Optional[bytes] = None,
    timeout: float = 30.0,
) -> Tuple[int, Dict[str, str], bytes]:
    request = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers=headers or {},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


def _json_request(
    method: str,
    url: str,
    *,
    headers: Dict[str, str],
) -> Tuple[int, Dict[str, Any]]:
    status, _response_headers, body = _request(method, url, headers=headers)
    try:
        payload = json.loads(body.decode("utf-8")) if body else {}
    except json.JSONDecodeError:
        payload = {"raw": body.decode("utf-8", errors="replace")[:500]}
    return status, payload


def _multipart(
    fields: Dict[str, str],
    file_field: str,
    file_path: Path,
) -> Tuple[bytes, str]:
    boundary = f"----voix-{uuid.uuid4().hex}"
    lines: List[bytes] = []
    for name, value in fields.items():
        lines.extend(
            [
                f"--{boundary}".encode(),
                f'Content-Disposition: form-data; name="{name}"'.encode(),
                b"",
                str(value).encode("utf-8"),
            ]
        )
    mime = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
    lines.extend(
        [
            f"--{boundary}".encode(),
            (
                f'Content-Disposition: form-data; name="{file_field}"; '
                f'filename="{file_path.name}"'
            ).encode(),
            f"Content-Type: {mime}".encode(),
            b"",
            file_path.read_bytes(),
            f"--{boundary}--".encode(),
            b"",
        ]
    )
    return b"\r\n".join(lines), f"multipart/form-data; boundary={boundary}"


def _wait_for_job(
    base_url: str,
    job_id: str,
    auth: Dict[str, str],
    *,
    timeout: float,
    poll_interval: float,
    verbose: bool,
) -> Dict[str, Any]:
    deadline = time.monotonic() + timeout
    last_stage = None
    while time.monotonic() < deadline:
        status, payload = _json_request(
            "GET", f"{base_url}/api/v1/jobs/{job_id}", headers=auth
        )
        if status != 200:
            raise RuntimeError(f"job status returned HTTP {status}: {payload}")
        stage = payload.get("progress", {}).get("stage")
        if verbose and stage != last_stage:
            message = payload.get("progress", {}).get("message", "")
            print(f"  {stage}: {message}")
            last_stage = stage
        if payload.get("status") in TERMINAL:
            return payload
        time.sleep(poll_interval)
    raise TimeoutError(f"job {job_id} did not finish within {timeout:.0f}s")


def _check_wav(path: Path) -> Dict[str, Any]:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        sample_rate = handle.getframerate()
        frames = handle.getnframes()
        sample_width = handle.getsampwidth()
    if channels != 1:
        raise ValueError(f"{path.name}: expected mono, got {channels} channels")
    if sample_rate != 24000:
        raise ValueError(f"{path.name}: expected 24000 Hz, got {sample_rate}")
    if frames <= 0:
        raise ValueError(f"{path.name}: WAV contains no frames")
    if sample_width != 2:
        raise ValueError(f"{path.name}: expected 16-bit PCM, got {sample_width * 8}-bit")
    return {
        "path": str(path),
        "channels": channels,
        "sample_rate": sample_rate,
        "frames": frames,
        "duration_seconds": round(frames / sample_rate, 3),
        "sample_width_bits": sample_width * 8,
    }


def run(args: argparse.Namespace) -> int:
    base_url = args.base_url.rstrip("/")
    auth = {"Authorization": f"Bearer {args.api_key}"}
    out_dir = Path(args.out_dir) if args.out_dir else Path(
        tempfile.mkdtemp(prefix="voix-api-smoke-")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    status, health = _json_request("GET", f"{base_url}/api/v1/health", headers={})
    if status != 200:
        print(f"Health check failed: HTTP {status} {health}", file=sys.stderr)
        return 2
    if not args.json:
        print(f"Health: {health.get('status')} device={health.get('device')}")
    if not health.get("ready"):
        print(f"API is not ready: {health}", file=sys.stderr)
        return 2

    status, capabilities = _json_request(
        "GET", f"{base_url}/api/v1/capabilities", headers={}
    )
    if status != 200:
        print(f"Capabilities failed: HTTP {status} {capabilities}", file=sys.stderr)
        return 2

    summary: Dict[str, Any] = {
        "base_url": base_url,
        "output_dir": str(out_dir),
        "health": health,
        "capabilities": capabilities,
        "jobs": [],
    }
    failures = 0

    for image in args.image:
        path = Path(image)
        if not path.is_file():
            print(f"Image not found: {path}", file=sys.stderr)
            failures += 1
            continue

        fields = {
            "text": args.text,
            "num_voices": str(args.num_voices),
            "temperature": str(args.temperature),
            "selection": args.selection,
            "consent": "true",
        }
        if args.watermark is not None:
            fields["watermark"] = "true" if args.watermark else "false"
        if args.consent_version:
            fields["consent_version"] = args.consent_version

        body, content_type = _multipart(fields, "face", path)
        request_headers = {**auth, "Content-Type": content_type}
        status, _response_headers, response_body = _request(
            "POST",
            f"{base_url}/api/v1/jobs",
            headers=request_headers,
            data=body,
            timeout=60.0,
        )
        try:
            created = json.loads(response_body.decode("utf-8"))
        except json.JSONDecodeError:
            created = {"raw": response_body.decode("utf-8", errors="replace")}

        if status != 202:
            print(f"Job creation failed for {path.name}: HTTP {status} {created}", file=sys.stderr)
            failures += 1
            summary["jobs"].append({"image": str(path), "status": "create_failed", "error": created})
            continue

        job_id = created["job_id"]
        if not args.json:
            print(f"Job {job_id} created for {path.name}")
        job_summary: Dict[str, Any] = {
            "image": str(path),
            "job_id": job_id,
            "candidates": [],
        }
        try:
            result = _wait_for_job(
                base_url,
                job_id,
                auth,
                timeout=args.timeout,
                poll_interval=args.poll_interval,
                verbose=not args.json,
            )
            job_summary["status"] = result.get("status")
            job_summary["latency_seconds"] = (
                result.get("result") or {}
            ).get("latency_seconds")
            if result.get("status") != "succeeded":
                failures += 1
                job_summary["error"] = result.get("error")
                print(f"  failed: {result.get('error')}", file=sys.stderr)
            else:
                for candidate in result["result"]["candidates"]:
                    audio_status, _headers, audio_body = _request(
                        "GET",
                        f"{base_url}{candidate['audio_url']}",
                        headers=auth,
                        timeout=60.0,
                    )
                    if audio_status != 200:
                        raise RuntimeError(
                            f"audio {candidate['index']} returned HTTP {audio_status}"
                        )
                    if not audio_body.startswith(b"RIFF"):
                        raise RuntimeError(
                            f"audio {candidate['index']} is not a RIFF/WAV payload"
                        )
                    target = out_dir / f"{path.stem}_candidate_{candidate['index']}.wav"
                    target.write_bytes(audio_body)
                    job_summary["candidates"].append(_check_wav(target))
                    if not args.json:
                        print(
                            f"  candidate {candidate['index']}: "
                            f"{job_summary['candidates'][-1]['duration_seconds']}s -> {target}"
                        )
        except (RuntimeError, TimeoutError, ValueError) as exc:
            failures += 1
            job_summary["status"] = "smoke_failed"
            job_summary["error"] = str(exc)
            print(f"  smoke test failed: {exc}", file=sys.stderr)
        finally:
            if not args.keep_jobs:
                _request("DELETE", f"{base_url}/api/v1/jobs/{job_id}", headers=auth)
        summary["jobs"].append(job_summary)

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"\nOutput directory: {out_dir}")
        print(f"Jobs: {len(summary['jobs'])}  failures: {failures}")
    return 0 if failures == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="End-to-end smoke test for a running VOIX API."
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--api-key",
        default=os.environ.get("VOIX_API_KEY"),
        help="API key (default: VOIX_API_KEY environment variable)",
    )
    parser.add_argument(
        "--image",
        action="append",
        required=True,
        help="Face image path; repeat for each face",
    )
    parser.add_argument(
        "--text",
        default="Hello. This synthetic voice was generated from a face image.",
    )
    parser.add_argument("--num-voices", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--selection", choices=("independent", "diverse"), default="independent")
    watermark = parser.add_mutually_exclusive_group()
    watermark.add_argument("--watermark", dest="watermark", action="store_true")
    watermark.add_argument("--no-watermark", dest="watermark", action="store_false")
    parser.set_defaults(watermark=None)
    parser.add_argument("--consent-version", default=None)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--poll-interval", type=float, default=1.0)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--keep-jobs", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if not args.api_key:
        parser.error("--api-key or VOIX_API_KEY is required")
    if not 1 <= args.num_voices <= 10:
        parser.error("--num-voices must be between 1 and 10")
    if not 0.0 <= args.temperature <= 3.0:
        parser.error("--temperature must be between 0 and 3")
    if args.temperature <= 0.001 and args.num_voices != 1:
        parser.error("--temperature 0 requires --num-voices 1")
    sys.exit(run(args))


if __name__ == "__main__":
    main()
