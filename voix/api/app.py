"""FastAPI application factory for the VOIX demo API.

Run with a factory so importing this module cannot start a misconfigured server
without an API key::

    uvicorn voix.api.app:create_app --factory --host 127.0.0.1 --port 8000

The CLI wraps the same factory in ``voix serve``.
"""

from __future__ import annotations

import logging
import math
import re
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Tuple

from fastapi import Depends, FastAPI, File, Form, Path, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response

from voix import __version__
from voix.api.config import ApiSettings
from voix.api.errors import (
    CONSENT_REQUIRED,
    INVALID_REQUEST,
    PAYLOAD_TOO_LARGE,
    RATE_LIMITED,
    SERVICE_NOT_READY,
    WATERMARK_REQUIRED,
    WATERMARK_UNAVAILABLE,
    ApiError,
    error_payload,
    install_error_handlers,
)
from voix.api.jobs import JobManager, SynthesisService
from voix.api.schemas import (
    CapabilitiesResponse,
    HealthResponse,
    JobCreatedResponse,
    JobStatusResponse,
)
from voix.api.security import (
    AuthContext,
    SlidingWindowRateLimiter,
    make_auth_dependency,
)
from voix.api.uploads import save_validated_image
from voix.service import SynthesisRequest, VoixService

logger = logging.getLogger("voix.api")

_JOB_ID_PATTERN = r"^[a-f0-9]{32}$"
_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _dedupe(values: List[str]) -> List[str]:
    return list(dict.fromkeys(values))


def summarize_preflight(
    report: Dict[str, Any], settings: ApiSettings
) -> Dict[str, Any]:
    """Convert a service preflight report into path-free API status data."""
    checks = report.get("checks") or []
    artifacts = [
        check
        for check in checks
        if check.get("role") in {"identity", "face features", "config"}
        and check.get("required", True)
    ]
    artifacts_ok = (
        all(bool(check.get("exists")) for check in artifacts)
        if artifacts
        else bool(report.get("ok", False))
    )

    tts = next((check for check in checks if check.get("role") == "tts"), None)
    watermarker = next(
        (check for check in checks if check.get("role") == "watermark"), None
    )
    tts_backend = bool(tts.get("exists")) if tts is not None else True
    tts_cache = bool(tts.get("cached")) if tts is not None else True
    watermarker_available = (
        bool(watermarker.get("exists")) if watermarker is not None else False
    )
    watermark_cache = (
        bool(watermarker.get("cached")) if watermarker is not None else False
    )

    errors: List[str] = []
    for message in report.get("errors", []):
        lowered = str(message).lower()
        if "manifest" in lowered:
            errors.append("manifest_error")
        elif "missing required" in lowered:
            errors.append("missing_artifact")
        elif "styletts2 is not installed" in lowered:
            errors.append("tts_backend_missing")
        elif "audioseal is not installed" in lowered:
            errors.append("watermarker_missing")
        elif "cuda is not available" in lowered:
            errors.append("cuda_unavailable")
        elif "mps" in lowered and "not available" in lowered:
            errors.append("mps_unavailable")
        else:
            errors.append("preflight_error")

    warnings: List[str] = []
    for message in report.get("warnings", []):
        lowered = str(message).lower()
        if "styletts2 checkpoints" in lowered:
            warnings.append("tts_cache_incomplete")
        elif "audioseal cache" in lowered:
            warnings.append("watermark_cache_incomplete")
        elif "vram" in lowered:
            warnings.append("low_vram")
        else:
            warnings.append("preflight_warning")

    if settings.watermark_required and not watermarker_available:
        errors.append("watermark_required_unavailable")
    if not artifacts_ok:
        errors.append("missing_artifact")
    if not tts_backend:
        errors.append("tts_backend_missing")

    errors = _dedupe(errors)
    warnings = _dedupe(warnings)
    ready = bool(report.get("ok", False)) and not errors
    if ready and warnings:
        status = "degraded"
    elif ready:
        status = "ready"
    else:
        status = "not_ready"

    return {
        "status": status,
        "ready": ready,
        "device": str(report.get("device") or settings.device or "unknown"),
        "checks": {
            "artifacts": artifacts_ok,
            "tts_backend": tts_backend,
            "tts_cache": tts_cache,
            "watermarker": watermarker_available,
            "watermark_cache": watermark_cache,
        },
        "warnings": warnings,
        "errors": errors,
        "watermarker_available": watermarker_available,
    }


def _validate_text(text: str, settings: ApiSettings) -> str:
    normalized = text.strip()
    if not normalized:
        raise ApiError(400, INVALID_REQUEST, "Text must not be empty.")
    if len(normalized) > settings.max_text_chars:
        raise ApiError(
            400,
            INVALID_REQUEST,
            f"Text must be at most {settings.max_text_chars} characters.",
        )
    if "\x00" in normalized:
        raise ApiError(400, INVALID_REQUEST, "Text contains an invalid character.")
    return normalized


def _validate_synthesis_parameters(
    *,
    num_voices: int,
    temperature: float,
    selection: str,
    seed: Optional[int],
    consent_version: str,
) -> None:
    if not 1 <= num_voices <= 10:
        raise ApiError(400, INVALID_REQUEST, "num_voices must be between 1 and 10.")
    if not math.isfinite(temperature) or not 0.0 <= temperature <= 3.0:
        raise ApiError(400, INVALID_REQUEST, "temperature must be between 0 and 3.")
    if temperature <= 0.001 and num_voices != 1:
        raise ApiError(
            400,
            INVALID_REQUEST,
            "temperature 0 requires exactly one candidate voice.",
        )
    if selection not in ("independent", "diverse"):
        raise ApiError(
            400,
            INVALID_REQUEST,
            "selection must be 'independent' or 'diverse'.",
        )
    if seed is not None and not 0 <= seed <= 2**31 - 1:
        raise ApiError(400, INVALID_REQUEST, "seed is out of range.")
    if not consent_version or len(consent_version) > 64:
        raise ApiError(400, INVALID_REQUEST, "consent_version is invalid.")


def create_app(
    settings: Optional[ApiSettings] = None,
    service: Optional[SynthesisService] = None,
) -> FastAPI:
    """Create the VOIX API app.

    ``settings`` and ``service`` are injectable for tests.  Production callers
    use the environment-backed defaults.
    """
    settings = settings or ApiSettings.from_env()
    service = service or VoixService(device=settings.device)
    if settings.api_key is None:
        logger.warning(
            "VOIX API is running without authentication because "
            "VOIX_API_ALLOW_INSECURE is enabled. Never expose this mode publicly."
        )
    jobs = JobManager(settings, service)
    require_auth = make_auth_dependency(settings)
    rate_limiter = SlidingWindowRateLimiter(
        settings.rate_limit_requests,
        settings.rate_limit_window_seconds,
    )
    started_at = time.monotonic()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        jobs.start()
        try:
            yield
        finally:
            jobs.shutdown()

    app = FastAPI(
        title="VOIX API",
        description=(
            "Face-conditioned voice generation. Upload a face image and text, "
            "poll a job, and retrieve 24 kHz WAV candidates."
        ),
        version=__version__,
        docs_url="/docs" if settings.enable_docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if settings.enable_docs else None,
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.service = service
    app.state.jobs = jobs
    app.state.started_at = started_at

    if settings.allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.allowed_origins),
            allow_credentials=False,
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=[
                "Authorization",
                "Content-Type",
                "X-API-Key",
                "X-Request-ID",
            ],
            expose_headers=["X-Request-ID"],
            max_age=600,
        )

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        incoming = request.headers.get("x-request-id", "")
        request_id = (
            incoming if _REQUEST_ID_PATTERN.fullmatch(incoming) else uuid.uuid4().hex
        )
        request.state.request_id = request_id

        response: Response
        content_length = request.headers.get("content-length")
        if (
            request.method == "POST"
            and content_length is not None
            and content_length.isdigit()
            and int(content_length) > settings.max_upload_bytes + 1024 * 1024
        ):
            response = JSONResponse(
                status_code=413,
                content=error_payload(
                    request,
                    PAYLOAD_TOO_LARGE,
                    "The request body is too large.",
                ),
            )
        else:
            response = await call_next(request)

        response.headers.setdefault("X-Request-ID", request_id)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = (
            "camera=(), microphone=(), geolocation=()"
        )
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
            response.headers["Pragma"] = "no-cache"
        if settings.enable_hsts:
            response.headers["Strict-Transport-Security"] = (
                "max-age=31536000; includeSubDomains"
            )
        return response

    install_error_handlers(app)

    @app.get("/", include_in_schema=False)
    def root() -> Dict[str, str]:
        return {
            "name": "VOIX API",
            "version": __version__,
            "docs": "/docs" if settings.enable_docs else "disabled",
        }

    @app.get(
        "/api/v1/health",
        response_model=HealthResponse,
        tags=["system"],
        summary="Readiness and queue status",
    )
    def health() -> Dict[str, Any]:
        try:
            report = service.preflight()
        except Exception:  # noqa: BLE001 - health must never crash
            logger.exception("health preflight failed")
            report = {
                "ok": False,
                "errors": ["preflight failed"],
                "warnings": [],
                "checks": [],
                "device": settings.device,
            }
        summary = summarize_preflight(report, settings)
        return {
            "status": summary["status"],
            "ready": summary["ready"],
            "device": summary["device"],
            "version": __version__,
            "checks": summary["checks"],
            "warnings": summary["warnings"],
            "errors": summary["errors"],
            "queue": jobs.queue_stats(),
        }

    @app.get(
        "/api/v1/capabilities",
        response_model=CapabilitiesResponse,
        tags=["system"],
        summary="Public synthesis limits and defaults",
    )
    def capabilities() -> Dict[str, Any]:
        try:
            report = service.preflight()
        except Exception:  # noqa: BLE001 - capabilities must not crash
            logger.exception("capabilities preflight failed")
            report = {"ok": False, "errors": [], "warnings": [], "checks": []}
        summary = summarize_preflight(report, settings)
        try:
            service_caps = service.get_capabilities()
        except Exception:  # noqa: BLE001
            service_caps = {}

        watermark_available = bool(summary["watermarker_available"])
        watermark_default = bool(settings.watermark_default and watermark_available)
        if settings.watermark_required:
            watermark_default = True

        return {
            "identity_path": str(
                service_caps.get(
                    "identity_path", "CFVN -> CVAE -> StyleAdapter -> StyleTTS2"
                )
            ),
            "candidate_count": {"min": 1, "max": 10, "default": settings.candidate_count_default},
            "temperature": {"min": 0.0, "max": 3.0, "default": settings.temperature_default},
            "selection": ["independent", "diverse"],
            "watermark": {
                "available": watermark_available,
                "cached": bool(summary["checks"]["watermark_cache"]),
                "default": watermark_default,
                "required": bool(settings.watermark_required),
            },
            "text": {"max_chars": settings.max_text_chars},
            "upload": {
                "max_mb": round(settings.max_upload_bytes / (1024 * 1024), 2),
                "formats": ["image/jpeg", "image/png", "image/webp"],
                "min_dimension": settings.min_image_dimension,
                "max_dimension": settings.max_image_dimension,
            },
            "audio": {"format": "wav", "sample_rate": 24000},
            "modes": {
                "stable": {
                    "temperature": 0.0,
                    "num_voices": 1,
                    "selection": "independent",
                },
                "explore": {
                    "temperature": settings.temperature_default,
                    "num_voices": settings.candidate_count_default,
                    "selection": settings.selection_default,
                },
            },
            "consent": {"required": True, "version": settings.consent_version},
        }

    @app.post(
        "/api/v1/jobs",
        response_model=JobCreatedResponse,
        status_code=202,
        tags=["jobs"],
        summary="Create a synthesis job",
    )
    def create_job(
        face: UploadFile = File(..., description="JPEG, PNG, or WebP face image"),
        text: str = Form(..., description="Text to synthesize"),
        num_voices: Optional[int] = Form(None),
        temperature: Optional[float] = Form(None),
        selection: Optional[str] = Form(None),
        seed: Optional[int] = Form(None),
        watermark: Optional[bool] = Form(None),
        consent: bool = Form(False),
        consent_version: Optional[str] = Form(None),
        auth: AuthContext = Depends(require_auth),
    ) -> Dict[str, Any]:
        retry_after = rate_limiter.hit(f"{auth.key_id}:{auth.client}")
        if retry_after is not None:
            raise ApiError(
                429,
                RATE_LIMITED,
                "Too many job requests. Try again shortly.",
                headers={"Retry-After": str(max(1, math.ceil(retry_after)))},
            )

        if consent is not True:
            raise ApiError(
                400,
                CONSENT_REQUIRED,
                "Consent to synthesize a synthetic voice is required.",
            )

        num_voices = (
            settings.candidate_count_default if num_voices is None else num_voices
        )
        temperature = (
            settings.temperature_default if temperature is None else temperature
        )
        selection = settings.selection_default if selection is None else selection

        normalized_text = _validate_text(text, settings)
        version = (consent_version or settings.consent_version).strip()
        _validate_synthesis_parameters(
            num_voices=num_voices,
            temperature=temperature,
            selection=selection,
            seed=seed,
            consent_version=version,
        )

        try:
            report = service.preflight()
        except Exception:  # noqa: BLE001
            logger.exception("job preflight failed")
            raise ApiError(
                503,
                SERVICE_NOT_READY,
                "The synthesis service is not ready. Check /api/v1/health.",
            ) from None
        summary = summarize_preflight(report, settings)
        if not summary["ready"]:
            raise ApiError(
                503,
                SERVICE_NOT_READY,
                "The synthesis service is not ready. Check /api/v1/health.",
            )
        watermark_available = bool(summary["watermarker_available"])
        use_watermark = (
            bool(settings.watermark_default and watermark_available)
            if watermark is None
            else bool(watermark)
        )
        if use_watermark and not watermark_available:
            raise ApiError(
                503,
                WATERMARK_UNAVAILABLE,
                "Watermarking is not available in this deployment.",
            )
        if settings.watermark_required and not use_watermark:
            raise ApiError(
                400,
                WATERMARK_REQUIRED,
                "This deployment requires watermarking.",
            )

        job_id, job_dir = jobs.allocate_job_dir()
        try:
            face.file.seek(0)
            data = face.file.read(settings.max_upload_bytes + 1)
            if len(data) > settings.max_upload_bytes:
                raise ApiError(
                    413,
                    PAYLOAD_TOO_LARGE,
                    "Image exceeds the upload size limit.",
                )
            face_path = save_validated_image(
                data,
                face.content_type,
                job_dir / "face.jpg",
                settings,
            )
            synthesis_request = SynthesisRequest(
                face_image=str(face_path),
                text=normalized_text,
                num_voices=num_voices,
                temperature=temperature,
                seed=seed,
                selection=selection,
                watermark=use_watermark,
            )
            try:
                synthesis_request.validate()
            except Exception:  # noqa: BLE001 - already validated above
                logger.exception("synthesis request validation failed")
                raise ApiError(
                    400,
                    INVALID_REQUEST,
                    "The synthesis request is invalid.",
                ) from None

            request_summary = {
                "num_voices": num_voices,
                "temperature": temperature,
                "selection": selection,
                "seed": seed,
                "watermark": use_watermark,
                "text_length": len(normalized_text),
                "consent_version": version,
            }
            job = jobs.submit(
                job_id=job_id,
                job_dir=job_dir,
                face_path=face_path,
                synthesis_request=synthesis_request,
                request_summary=request_summary,
            )
        except Exception:
            jobs.discard_job_dir(job_dir)
            raise

        snapshot = jobs.get_job(job.id)
        return {
            "job_id": job.id,
            "status": snapshot["status"],
            "created_at": snapshot["created_at"],
            "poll_url": f"/api/v1/jobs/{job.id}",
        }

    @app.get(
        "/api/v1/jobs/{job_id}",
        response_model=JobStatusResponse,
        tags=["jobs"],
        summary="Read job status and results",
    )
    def get_job(
        job_id: str = Path(..., pattern=_JOB_ID_PATTERN),
        auth: AuthContext = Depends(require_auth),
    ) -> Dict[str, Any]:
        return jobs.get_job(job_id)

    @app.get(
        "/api/v1/jobs/{job_id}/audio/{index}",
        response_class=FileResponse,
        tags=["jobs"],
        summary="Download one 24 kHz WAV candidate",
    )
    def get_audio(
        job_id: str = Path(..., pattern=_JOB_ID_PATTERN),
        index: int = Path(..., ge=1, le=10),
        download: bool = Query(False),
        auth: AuthContext = Depends(require_auth),
    ) -> FileResponse:
        path, filename = jobs.resolve_audio(job_id, index)
        disposition = "attachment" if download else "inline"
        return FileResponse(
            path,
            media_type="audio/wav",
            headers={
                "Content-Disposition": f'{disposition}; filename="{filename}"',
                "Cache-Control": "no-store",
            },
        )

    @app.delete(
        "/api/v1/jobs/{job_id}",
        status_code=204,
        response_class=Response,
        tags=["jobs"],
        summary="Cancel or delete a job",
    )
    def delete_job(
        job_id: str = Path(..., pattern=_JOB_ID_PATTERN),
        auth: AuthContext = Depends(require_auth),
    ) -> Response:
        jobs.delete_job(job_id)
        return Response(status_code=204)

    return app
