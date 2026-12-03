"""Stable error responses for the VOIX API.

Clients receive a small error envelope with a machine-readable code, a generic
message, and the request id.  Exception details and filesystem paths stay in the
server log.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger("voix.api")

INVALID_REQUEST = "invalid_request"
CONSENT_REQUIRED = "consent_required"
UNSUPPORTED_MEDIA_TYPE = "unsupported_media_type"
PAYLOAD_TOO_LARGE = "payload_too_large"
INVALID_IMAGE = "invalid_image"
IMAGE_TOO_SMALL = "image_too_small"
IMAGE_TOO_LARGE = "image_too_large"
UNAUTHORIZED = "unauthorized"
RATE_LIMITED = "rate_limited"
QUEUE_FULL = "queue_full"
SERVICE_NOT_READY = "service_not_ready"
WATERMARK_UNAVAILABLE = "watermark_unavailable"
WATERMARK_REQUIRED = "watermark_required"
JOB_NOT_FOUND = "job_not_found"
JOB_NOT_READY = "job_not_ready"
AUDIO_NOT_FOUND = "audio_not_found"
FACE_NOT_DETECTED = "face_not_detected"
OUT_OF_MEMORY = "out_of_memory"
BACKEND_UNAVAILABLE = "backend_unavailable"
SYNTHESIS_FAILED = "synthesis_failed"
INTERNAL_ERROR = "internal_error"
NOT_FOUND = "not_found"
METHOD_NOT_ALLOWED = "method_not_allowed"


class ApiError(Exception):
    """An error that maps directly to the public API envelope."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        headers: Optional[Dict[str, str]] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.headers = headers or {}


def request_id(request: Request) -> str:
    """Return the request id assigned by the middleware, if any."""
    return str(getattr(request.state, "request_id", "unknown"))


def error_payload(request: Request, code: str, message: str) -> Dict[str, Any]:
    return {
        "error": {
            "code": code,
            "message": message,
            "request_id": request_id(request),
        }
    }


def _response(
    request: Request,
    status_code: int,
    code: str,
    message: str,
    headers: Optional[Dict[str, str]] = None,
) -> JSONResponse:
    merged = {"X-Request-ID": request_id(request)}
    if headers:
        merged.update(headers)
    return JSONResponse(
        status_code=status_code,
        content=error_payload(request, code, message),
        headers=merged,
    )


def install_error_handlers(app: FastAPI) -> None:
    """Register the API-wide exception handlers."""

    @app.exception_handler(ApiError)
    async def _api_error(request: Request, exc: ApiError) -> JSONResponse:
        return _response(
            request,
            exc.status_code,
            exc.code,
            exc.message,
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        fields = []
        for item in exc.errors()[:8]:
            location = [str(part) for part in item.get("loc", ()) if part != "body"]
            if location:
                fields.append(".".join(location))
        detail = f"Invalid request fields: {', '.join(dict.fromkeys(fields))}." if fields else (
            "Request validation failed."
        )
        return _response(request, 422, INVALID_REQUEST, detail)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        if exc.status_code == 404:
            code, message = NOT_FOUND, "The requested resource was not found."
        elif exc.status_code == 405:
            code, message = METHOD_NOT_ALLOWED, "The HTTP method is not allowed."
        else:
            code, message = INVALID_REQUEST, "The request could not be completed."
        headers = dict(getattr(exc, "headers", None) or {})
        return _response(request, exc.status_code, code, message, headers=headers)

    @app.exception_handler(Exception)
    async def _unhandled_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "unhandled API error request_id=%s type=%s",
            request_id(request),
            type(exc).__name__,
        )
        return _response(
            request,
            500,
            INTERNAL_ERROR,
            "An internal error occurred.",
        )
