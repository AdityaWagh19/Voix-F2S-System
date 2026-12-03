"""HTTP API contract tests using a fake synthesis service.

These tests exercise authentication, upload validation, queue behaviour, job
status, audio retrieval, cancellation, and path-free errors without loading any
neural checkpoint or touching the GPU.
"""

from __future__ import annotations

import asyncio
import copy
import io
import json
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import httpx
import numpy as np
import pytest
from PIL import Image, ImageDraw

from voix.api.app import create_app
from voix.api.config import ApiSettings
from voix.api.jobs import classify_synthesis_error, parse_progress_message
from voix.service import SynthesisResponse, VoiceCandidate

TEST_KEY = "test-api-key-0123456789abcdef"
AUTH = {"Authorization": f"Bearer {TEST_KEY}"}
TERMINAL = {"succeeded", "failed", "cancelled"}


def _image_bytes(
    size: tuple[int, int] = (512, 512),
    fmt: str = "JPEG",
    color: tuple[int, int, int] = (214, 182, 158),
) -> bytes:
    image = Image.new("RGB", size, color)
    draw = ImageDraw.Draw(image)
    width, height = size
    draw.ellipse(
        [width * 0.25, height * 0.18, width * 0.75, height * 0.72],
        fill=(120, 90, 70),
    )
    draw.ellipse(
        [width * 0.36, height * 0.36, width * 0.42, height * 0.42],
        fill=(20, 20, 20),
    )
    draw.ellipse(
        [width * 0.58, height * 0.36, width * 0.64, height * 0.42],
        fill=(20, 20, 20),
    )
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    image.close()
    return buffer.getvalue()


def _animated_png_bytes(size: tuple[int, int] = (512, 512)) -> bytes:
    frames = [
        Image.new("RGB", size, (210, 180, 150)),
        Image.new("RGB", size, (150, 180, 210)),
    ]
    buffer = io.BytesIO()
    frames[0].save(
        buffer,
        format="PNG",
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0,
    )
    for frame in frames:
        frame.close()
    return buffer.getvalue()


def _fake_preflight_report() -> Dict[str, Any]:
    return {
        "ok": True,
        "errors": [],
        "warnings": [],
        "device": "cpu",
        "cuda_available": False,
        "checks": [
            {
                "name": "CFVN",
                "path": "/private/models/cfvn.pt",
                "exists": True,
                "required": True,
                "role": "identity",
            },
            {
                "name": "StyleTTS2 neural backend",
                "path": "/private/cache/styletts2",
                "exists": True,
                "cached": True,
                "required": True,
                "role": "tts",
            },
            {
                "name": "AudioSeal watermarker",
                "path": "/private/cache/audioseal",
                "exists": True,
                "cached": True,
                "required": False,
                "role": "watermark",
            },
        ],
    }


class FakeService:
    def __init__(self) -> None:
        self.synth_calls = []
        self.preflight_calls = []
        self.preflight_report = _fake_preflight_report()
        self.fail_with: Optional[BaseException] = None
        self.block: Optional[threading.Event] = None

    def preflight(self, request=None):
        self.preflight_calls.append(request)
        return copy.deepcopy(self.preflight_report)

    def get_capabilities(self):
        return {
            "identity_path": "CFVN -> CVAE -> StyleAdapter -> StyleTTS2",
            "candidate_count": "1-10",
            "temperature": "0.0-3.0; 0 selects one deterministic candidate",
            "selection_modes": "independent, diverse",
            "watermarking": "AudioSeal, opt-in",
            "backends": "neural, formant fallback",
        }

    def synthesize(self, request, progress_callback=None):
        self.synth_calls.append(request)
        if progress_callback:
            progress_callback("Preparing face representation...")
            progress_callback("Face identity mapped to voice embedding.")
        if self.block is not None:
            self.block.wait(timeout=10)
        if self.fail_with is not None:
            raise self.fail_with

        candidates = []
        for index in range(1, request.num_voices + 1):
            if progress_callback:
                progress_callback(
                    f"Synthesizing candidate {index}/{request.num_voices}..."
                )
            samples = np.sin(
                2 * np.pi * (180 + index * 10) * np.arange(2400) / 24000
            ).astype(np.float32)
            candidates.append(
                VoiceCandidate(
                    index=index,
                    waveform=samples * 0.1,
                    duration_seconds=0.1,
                    is_watermarked=bool(request.watermark),
                    watermark_status="embedded"
                    if request.watermark
                    else "disabled",
                    backend="fake",
                    f0_mean_hz=180.0 + index,
                    rms_energy=0.05,
                    peak_amplitude=0.1,
                )
            )
            if progress_callback:
                progress_callback(
                    f"Candidate {index}/{request.num_voices} synthesized."
                )
        if progress_callback:
            progress_callback("Synthesis complete.")
        return SynthesisResponse(
            request_id="fake",
            face_image=request.face_image,
            text=request.text,
            candidates=candidates,
            latency_seconds=0.01,
            execution_device="cpu",
        )


@pytest.fixture
def api_factory(tmp_path):
    apps = []

    def make(**overrides):
        values = {
            "api_key": TEST_KEY,
            "storage_dir": tmp_path / f"jobs-{len(apps)}",
            "rate_limit_requests": 1000,
            "rate_limit_window_seconds": 60,
            "max_active_jobs": 8,
            "job_ttl_seconds": 3600,
            "janitor_interval_seconds": 3600,
            "enable_docs": True,
        }
        values.update(overrides)
        settings = ApiSettings(**values)
        service = FakeService()
        app = create_app(settings=settings, service=service)
        app.state.jobs.start()
        apps.append(app)
        return app, service, settings

    yield make
    for app in apps:
        app.state.jobs.shutdown()


def _client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    )


async def _create_job(
    client: httpx.AsyncClient,
    *,
    headers: Optional[Dict[str, str]] = None,
    image: Optional[bytes] = None,
    filename: str = "face.jpg",
    content_type: str = "image/jpeg",
    data: Optional[Dict[str, Any]] = None,
):
    form = {
        "text": "Hello from the VOIX API test.",
        "num_voices": "1",
        "temperature": "0",
        "selection": "independent",
        "watermark": "false",
        "consent": "true",
    }
    if data:
        form.update(data)
    return await client.post(
        "/api/v1/jobs",
        data=form,
        files={
            "face": (
                filename,
                image if image is not None else _image_bytes(),
                content_type,
            )
        },
        headers=AUTH if headers is None else headers,
    )


async def _wait_for_job(
    client: httpx.AsyncClient, job_id: str, timeout: float = 5.0
) -> Dict[str, Any]:
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        response = await client.get(f"/api/v1/jobs/{job_id}", headers=AUTH)
        assert response.status_code == 200, response.text
        last = response.json()
        if last["status"] in TERMINAL:
            return last
        await asyncio.sleep(0.02)
    raise AssertionError(f"job did not finish in time: {last}")


@pytest.mark.asyncio
async def test_health_is_public_and_path_free(api_factory):
    app, _service, _settings = api_factory()
    async with _client(app) as client:
        response = await client.get("/api/v1/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ready"
    assert payload["ready"] is True
    assert payload["checks"]["artifacts"] is True
    assert payload["queue"]["worker_alive"] is True
    assert "/private/" not in response.text
    assert str(_settings.storage_dir) not in response.text
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-request-id"]


@pytest.mark.asyncio
async def test_health_degrades_on_warning(api_factory):
    app, service, _settings = api_factory()
    service.preflight_report["warnings"] = ["StyleTTS2 checkpoints are not cached."]
    async with _client(app) as client:
        response = await client.get("/api/v1/health")
    payload = response.json()
    assert payload["status"] == "degraded"
    assert payload["ready"] is True
    assert payload["warnings"] == ["tts_cache_incomplete"]


@pytest.mark.asyncio
async def test_health_not_ready_on_error(api_factory):
    app, service, _settings = api_factory()
    service.preflight_report["ok"] = False
    service.preflight_report["errors"] = ["Missing required artifact: CFVN"]
    async with _client(app) as client:
        response = await client.get("/api/v1/health")
    payload = response.json()
    assert payload["status"] == "not_ready"
    assert payload["ready"] is False
    assert payload["errors"] == ["missing_artifact"]
    assert "/private/" not in response.text


@pytest.mark.asyncio
async def test_capabilities_are_public_and_demographic_free(api_factory):
    app, _service, _settings = api_factory()
    async with _client(app) as client:
        response = await client.get("/api/v1/capabilities")
    assert response.status_code == 200
    payload = response.json()
    assert payload["candidate_count"] == {"min": 1, "max": 10, "default": 3}
    assert payload["audio"] == {"format": "wav", "sample_rate": 24000}
    assert payload["modes"]["stable"]["temperature"] == 0.0
    assert payload["watermark"]["available"] is True

    def _keys(value):
        if isinstance(value, dict):
            for key, child in value.items():
                yield str(key).lower()
                yield from _keys(child)
        elif isinstance(value, list):
            for child in value:
                yield from _keys(child)

    all_keys = set(_keys(payload))
    assert "gender" not in all_keys
    assert "age" not in all_keys


@pytest.mark.asyncio
async def test_server_defaults_are_used_when_fields_are_omitted(api_factory):
    app, _service, _settings = api_factory(
        candidate_count_default=2,
        temperature_default=0.5,
        selection_default="independent",
    )
    async with _client(app) as client:
        created = await client.post(
            "/api/v1/jobs",
            data={
                "text": "Use the server defaults.",
                "consent": "true",
                "watermark": "false",
            },
            files={"face": ("face.jpg", _image_bytes(), "image/jpeg")},
            headers=AUTH,
        )
        assert created.status_code == 202, created.text
        status = await _wait_for_job(client, created.json()["job_id"])

    assert status["status"] == "succeeded", status
    assert status["request"]["num_voices"] == 2
    assert status["request"]["temperature"] == 0.5
    assert status["request"]["selection"] == "independent"
    assert len(status["result"]["candidates"]) == 2


@pytest.mark.asyncio
async def test_jobs_require_authentication(api_factory):
    app, service, _settings = api_factory()
    async with _client(app) as client:
        create = await _create_job(client, headers={})
        missing = await client.get("/api/v1/jobs/" + "a" * 32)
        malformed = await client.get(
            "/api/v1/jobs/" + "a" * 32,
            headers={"Authorization": "Basic abc"},
        )
    assert create.status_code == 401
    assert create.json()["error"]["code"] == "unauthorized"
    assert create.headers["www-authenticate"] == "Bearer"
    assert missing.status_code == 401
    assert malformed.status_code == 401
    assert service.synth_calls == []


@pytest.mark.asyncio
async def test_x_api_key_header_is_accepted(api_factory):
    app, _service, _settings = api_factory()
    async with _client(app) as client:
        response = await _create_job(client, headers={"X-API-Key": TEST_KEY})
    assert response.status_code == 202


@pytest.mark.asyncio
async def test_consent_is_required(api_factory):
    app, service, _settings = api_factory()
    async with _client(app) as client:
        response = await _create_job(client, data={"consent": "false"})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "consent_required"
    assert service.synth_calls == []


@pytest.mark.asyncio
async def test_create_poll_audio_and_delete(api_factory):
    app, service, settings = api_factory()
    async with _client(app) as client:
        created = await _create_job(
            client,
            data={
                "num_voices": "2",
                "temperature": "1.0",
                "selection": "diverse",
                "watermark": "true",
            },
        )
        assert created.status_code == 202, created.text
        payload = created.json()
        assert payload["status"] in {"queued", "running", "succeeded"}
        job_id = payload["job_id"]

        status = await _wait_for_job(client, job_id)
        assert status["status"] == "succeeded", status
        assert status["error"] is None
        assert status["progress"]["stage"] == "complete"
        assert len(status["result"]["candidates"]) == 2
        assert status["result"]["execution_device"] == "cpu"
        assert status["request"]["watermark"] is True
        assert status["request"]["text_length"] > 0
        assert all("file_path" not in c for c in status["result"]["candidates"])
        assert str(settings.storage_dir) not in json.dumps(status)
        assert not (settings.storage_dir / job_id / "face.jpg").exists()
        assert service.synth_calls[0].watermark is True

        first = status["result"]["candidates"][0]
        audio = await client.get(first["audio_url"], headers=AUTH)
        assert audio.status_code == 200
        assert audio.headers["content-type"] == "audio/wav"
        assert audio.headers["cache-control"] == "no-store"
        assert "inline" in audio.headers["content-disposition"]
        assert audio.content[:4] == b"RIFF"

        download = await client.get(first["download_url"], headers=AUTH)
        assert download.status_code == 200
        assert "attachment" in download.headers["content-disposition"]

        missing_audio = await client.get(
            f"/api/v1/jobs/{job_id}/audio/3", headers=AUTH
        )
        assert missing_audio.status_code == 404
        assert missing_audio.json()["error"]["code"] == "audio_not_found"

        deleted = await client.delete(f"/api/v1/jobs/{job_id}", headers=AUTH)
        assert deleted.status_code == 204
        assert not (settings.storage_dir / job_id).exists()

        gone = await client.get(f"/api/v1/jobs/{job_id}", headers=AUTH)
        assert gone.status_code == 404
        assert gone.json()["error"]["code"] == "job_not_found"
        audio_gone = await client.get(first["audio_url"], headers=AUTH)
        assert audio_gone.status_code == 404


@pytest.mark.asyncio
async def test_failed_job_hides_internal_details(api_factory):
    app, service, settings = api_factory()
    service.fail_with = ValueError(
        "No face detected in image: /private/uploads/face.jpg"
    )
    async with _client(app) as client:
        created = await _create_job(client)
        job_id = created.json()["job_id"]
        status = await _wait_for_job(client, job_id)

    assert status["status"] == "failed"
    assert status["result"] is None
    assert status["error"] == {
        "code": "face_not_detected",
        "message": "No face was detected in the uploaded image.",
    }
    assert "/private/" not in json.dumps(status)
    assert not (settings.storage_dir / job_id).exists()


@pytest.mark.asyncio
async def test_upload_type_and_signature_validation(api_factory):
    app, service, settings = api_factory()

    async with _client(app) as client:
        wrong_declared = await _create_job(
            client,
            image=_image_bytes(fmt="PNG"),
            filename="face.png",
            content_type="image/jpeg",
        )
        not_image = await _create_job(
            client,
            image=b"this is not an image",
            content_type="image/jpeg",
        )
        unsupported = await _create_job(
            client,
            image=_image_bytes(fmt="GIF"),
            filename="face.gif",
            content_type="image/gif",
        )
        too_small = await _create_job(
            client, image=_image_bytes(size=(128, 128))
        )
        too_large = await _create_job(
            client, image=_image_bytes(size=(4200, 4200))
        )
        corrupt = await _create_job(
            client,
            image=b"\xff\xd8\xff" + b"not a valid jpeg payload",
            content_type="image/jpeg",
        )
        animated = await _create_job(
            client,
            image=_animated_png_bytes(),
            filename="face.png",
            content_type="image/png",
        )

    assert wrong_declared.status_code == 415
    assert wrong_declared.json()["error"]["code"] == "unsupported_media_type"
    assert not_image.status_code == 415
    assert unsupported.status_code == 415
    assert too_small.status_code == 400
    assert too_small.json()["error"]["code"] == "image_too_small"
    assert too_large.status_code == 400
    assert too_large.json()["error"]["code"] == "image_too_large"
    assert corrupt.status_code == 400
    assert corrupt.json()["error"]["code"] == "invalid_image"
    assert animated.status_code == 400
    assert animated.json()["error"]["code"] == "invalid_image"
    assert service.synth_calls == []
    assert list(settings.storage_dir.glob("*")) == []


@pytest.mark.asyncio
async def test_upload_size_limit(api_factory):
    app, _service, _settings = api_factory(max_upload_bytes=1000)
    async with _client(app) as client:
        response = await _create_job(client)
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


@pytest.mark.asyncio
async def test_synthesis_parameter_validation(api_factory):
    app, _service, _settings = api_factory()
    async with _client(app) as client:
        too_long = await _create_job(client, data={"text": "x" * 601})
        deterministic_many = await _create_job(
            client, data={"temperature": "0", "num_voices": "2"}
        )
        bad_selection = await _create_job(client, data={"selection": "random"})
        bad_count = await _create_job(client, data={"num_voices": "11"})
        bad_seed = await _create_job(client, data={"seed": "-1"})

    for response in (
        too_long,
        deterministic_many,
        bad_selection,
        bad_count,
        bad_seed,
    ):
        assert response.status_code in {400, 422}
        assert response.json()["error"]["code"] == "invalid_request"


@pytest.mark.asyncio
async def test_rate_limit(api_factory):
    app, _service, _settings = api_factory(
        rate_limit_requests=2, rate_limit_window_seconds=60
    )
    async with _client(app) as client:
        first = await _create_job(client)
        second = await _create_job(client)
        third = await _create_job(client)
    assert first.status_code == 202
    assert second.status_code == 202
    assert third.status_code == 429
    assert third.json()["error"]["code"] == "rate_limited"
    assert int(third.headers["retry-after"]) >= 1


@pytest.mark.asyncio
async def test_queue_full(api_factory):
    app, service, _settings = api_factory(max_active_jobs=1)
    service.block = threading.Event()
    async with _client(app) as client:
        first = await _create_job(client)
        assert first.status_code == 202
        job_id = first.json()["job_id"]

        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            status = await client.get(f"/api/v1/jobs/{job_id}", headers=AUTH)
            if status.json()["status"] == "running":
                break
            await asyncio.sleep(0.02)
        else:
            raise AssertionError("first job never started")

        second = await _create_job(client)
        assert second.status_code == 503
        assert second.json()["error"]["code"] == "queue_full"
        service.block.set()
        await _wait_for_job(client, job_id)


@pytest.mark.asyncio
async def test_watermark_availability_and_requirement(api_factory):
    app, service, _settings = api_factory(watermark_default=True)
    service.preflight_report["checks"] = [
        check
        for check in service.preflight_report["checks"]
        if check.get("role") != "watermark"
    ] + [
        {
            "name": "AudioSeal watermarker",
            "path": "/private/cache/audioseal",
            "exists": False,
            "cached": False,
            "required": False,
            "role": "watermark",
        }
    ]
    async with _client(app) as client:
        default = await _create_job(client)
        explicit = await _create_job(client, data={"watermark": "true"})
        await _wait_for_job(client, default.json()["job_id"])
        capabilities = await client.get("/api/v1/capabilities")

    assert default.status_code == 202
    assert explicit.status_code == 503
    assert explicit.json()["error"]["code"] == "watermark_unavailable"
    assert capabilities.json()["watermark"]["available"] is False
    assert capabilities.json()["watermark"]["default"] is False
    assert service.synth_calls[0].watermark is False


@pytest.mark.asyncio
async def test_watermark_can_be_required(api_factory):
    app, _service, _settings = api_factory(watermark_required=True)
    async with _client(app) as client:
        response = await _create_job(client, data={"watermark": "false"})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "watermark_required"


@pytest.mark.asyncio
async def test_delete_queued_job_never_synthesizes(api_factory):
    app, service, _settings = api_factory(max_active_jobs=2)
    service.block = threading.Event()
    async with _client(app) as client:
        first = await _create_job(client)
        second = await _create_job(client)
        assert first.status_code == 202
        assert second.status_code == 202
        second_id = second.json()["job_id"]

        await asyncio.sleep(0.05)
        deleted = await client.delete(f"/api/v1/jobs/{second_id}", headers=AUTH)
        assert deleted.status_code == 204
        service.block.set()
        await _wait_for_job(client, first.json()["job_id"])
        await asyncio.sleep(0.2)

    assert len(service.synth_calls) == 1
    async with _client(app) as client:
        gone = await client.get(f"/api/v1/jobs/{second_id}", headers=AUTH)
    assert gone.status_code == 404


@pytest.mark.asyncio
async def test_delete_running_job_discards_audio(api_factory):
    app, service, settings = api_factory()
    service.block = threading.Event()
    async with _client(app) as client:
        created = await _create_job(client)
        job_id = created.json()["job_id"]
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            status = await client.get(f"/api/v1/jobs/{job_id}", headers=AUTH)
            if status.json()["status"] == "running":
                break
            await asyncio.sleep(0.02)
        else:
            raise AssertionError("job never started")

        deleted = await client.delete(f"/api/v1/jobs/{job_id}", headers=AUTH)
        assert deleted.status_code == 204
        service.block.set()

        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if not (settings.storage_dir / job_id).exists():
                break
            await asyncio.sleep(0.02)
        else:
            raise AssertionError("cancelled job directory was not cleaned up")

        gone = await client.get(f"/api/v1/jobs/{job_id}", headers=AUTH)
        assert gone.status_code == 404


@pytest.mark.asyncio
async def test_expired_finished_job_is_removed(api_factory):
    app, _service, settings = api_factory(job_ttl_seconds=60)
    async with _client(app) as client:
        created = await _create_job(client)
        job_id = created.json()["job_id"]
        status = await _wait_for_job(client, job_id)
        assert status["status"] == "succeeded"

        manager = app.state.jobs
        job = manager._jobs[job_id]
        job.finished_at = datetime.now(timezone.utc) - timedelta(seconds=61)
        assert manager.expire_stale_jobs() == 1

        gone = await client.get(f"/api/v1/jobs/{job_id}", headers=AUTH)
        assert gone.status_code == 404
        assert gone.json()["error"]["code"] == "job_not_found"
        assert not (settings.storage_dir / job_id).exists()


def test_api_settings_require_a_safe_key_and_exact_origins():
    with pytest.raises(ValueError):
        ApiSettings()
    with pytest.raises(ValueError):
        ApiSettings(api_key="too-short")
    with pytest.raises(ValueError):
        ApiSettings(api_key="k" * 32, allowed_origins=("*",))
    with pytest.raises(ValueError):
        ApiSettings(
            api_key="k" * 32,
            temperature_default=0.0,
            candidate_count_default=2,
        )

    insecure = ApiSettings(allow_insecure=True)
    assert insecure.api_key is None
    assert ApiSettings(api_key="k" * 32).api_key == "k" * 32


@pytest.mark.asyncio
async def test_cors_allows_only_configured_origin(api_factory):
    app, _service, _settings = api_factory(
        allowed_origins=("http://localhost:3000",)
    )
    async with _client(app) as client:
        allowed = await client.get(
            "/api/v1/health",
            headers={"Origin": "http://localhost:3000"},
        )
        denied = await client.get(
            "/api/v1/health",
            headers={"Origin": "http://evil.example"},
        )
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert "access-control-allow-origin" not in denied.headers


@pytest.mark.asyncio
async def test_docs_can_be_disabled(api_factory):
    app, _service, _settings = api_factory(enable_docs=False)
    async with _client(app) as client:
        docs = await client.get("/docs")
        schema = await client.get("/openapi.json")
    assert docs.status_code == 404
    assert schema.status_code == 404


@pytest.mark.asyncio
async def test_invalid_job_id_is_rejected(api_factory):
    app, _service, _settings = api_factory()
    async with _client(app) as client:
        response = await client.get("/api/v1/jobs/not-a-job-id", headers=AUTH)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"


def test_progress_mapping_is_stable():
    assert parse_progress_message("Preparing face representation...")[0] == (
        "face_analysis"
    )
    stage, _message, current, total = parse_progress_message(
        "Synthesizing candidate 2/3..."
    )
    assert (stage, current, total) == ("synthesis", 2, 3)
    stage, _message, current, total = parse_progress_message(
        "Embedding AudioSeal watermark for candidate 2/3..."
    )
    assert (stage, current, total) == ("watermarking", 2, 3)
    assert parse_progress_message("CUDA ran out of memory; retrying.")[0] == (
        "cpu_fallback"
    )


def test_error_classification_uses_safe_messages():
    code, message = classify_synthesis_error(
        ValueError("No face detected in image: C:/private/face.jpg")
    )
    assert code == "face_not_detected"
    assert "C:/private" not in message

    code, _message = classify_synthesis_error(
        RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")
    )
    assert code == "out_of_memory"
