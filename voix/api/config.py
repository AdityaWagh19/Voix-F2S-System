"""Runtime configuration for the VOIX HTTP API.

All values come from environment variables so the same image works locally and
in a container.  The defaults are intentionally conservative for a public demo:
one synthesis worker, a small active-job cap, short-lived jobs, and an API key
that must be supplied explicitly.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

from voix.utils.paths import project_path


def _env(name: str, default: Optional[str] = None) -> Optional[str]:
    value = os.environ.get(name)
    if value is None:
        return default
    value = value.strip()
    return value or default


def _env_bool(name: str, default: bool) -> bool:
    value = _env(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = _env(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc


def _env_float(name: str, default: float) -> float:
    value = _env(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {value!r}") from exc


def _env_origins(name: str) -> Tuple[str, ...]:
    value = _env(name)
    if not value:
        return ()
    return tuple(part.strip().rstrip("/") for part in value.split(",") if part.strip())


@dataclass(frozen=True)
class ApiSettings:
    """Immutable API settings shared by the app and the job manager."""

    api_key: Optional[str] = None
    allow_insecure: bool = False
    device: Optional[str] = None
    storage_dir: Path = field(
        default_factory=lambda: project_path(".cache", "api", "jobs")
    )

    max_upload_bytes: int = 8 * 1024 * 1024
    max_text_chars: int = 600
    min_image_dimension: int = 256
    max_image_dimension: int = 4096
    max_output_dimension: int = 2048

    rate_limit_requests: int = 10
    rate_limit_window_seconds: int = 60
    max_active_jobs: int = 8
    job_ttl_seconds: int = 3600
    janitor_interval_seconds: int = 30

    candidate_count_default: int = 3
    temperature_default: float = 1.0
    selection_default: str = "diverse"
    watermark_default: bool = True
    watermark_required: bool = False
    consent_version: str = "2026-12-03"

    allowed_origins: Tuple[str, ...] = ()
    enable_docs: bool = True
    enable_hsts: bool = False
    trust_proxy_headers: bool = False

    @classmethod
    def from_env(cls) -> "ApiSettings":
        """Build settings from ``VOIX_API_*`` environment variables."""
        api_key = _env("VOIX_API_KEY")
        allow_insecure = _env_bool("VOIX_API_ALLOW_INSECURE", False)

        max_upload_mb = _env_float("VOIX_API_MAX_UPLOAD_MB", 8.0)
        storage = _env("VOIX_API_DATA_DIR")
        storage_dir = Path(storage).expanduser() if storage else project_path(
            ".cache", "api", "jobs"
        )

        return cls(
            api_key=api_key,
            allow_insecure=allow_insecure,
            device=_env("VOIX_API_DEVICE", _env("VOIX_DEVICE")),
            storage_dir=storage_dir,
            max_upload_bytes=int(max_upload_mb * 1024 * 1024),
            max_text_chars=_env_int("VOIX_API_MAX_TEXT_CHARS", 600),
            min_image_dimension=_env_int("VOIX_API_MIN_IMAGE_DIMENSION", 256),
            max_image_dimension=_env_int("VOIX_API_MAX_IMAGE_DIMENSION", 4096),
            max_output_dimension=_env_int("VOIX_API_MAX_OUTPUT_DIMENSION", 2048),
            rate_limit_requests=_env_int("VOIX_API_RATE_LIMIT_REQUESTS", 10),
            rate_limit_window_seconds=_env_int("VOIX_API_RATE_LIMIT_WINDOW_SECONDS", 60),
            max_active_jobs=_env_int("VOIX_API_MAX_ACTIVE_JOBS", 8),
            job_ttl_seconds=_env_int("VOIX_API_JOB_TTL_SECONDS", 3600),
            janitor_interval_seconds=_env_int("VOIX_API_JANITOR_INTERVAL_SECONDS", 30),
            candidate_count_default=_env_int("VOIX_API_DEFAULT_CANDIDATES", 3),
            temperature_default=_env_float("VOIX_API_DEFAULT_TEMPERATURE", 1.0),
            selection_default=_env("VOIX_API_DEFAULT_SELECTION", "diverse") or "diverse",
            watermark_default=_env_bool("VOIX_API_WATERMARK_DEFAULT", True),
            watermark_required=_env_bool("VOIX_API_WATERMARK_REQUIRED", False),
            consent_version=_env("VOIX_API_CONSENT_VERSION", "2026-12-03") or "2026-12-03",
            allowed_origins=_env_origins("VOIX_API_CORS_ORIGINS"),
            enable_docs=_env_bool("VOIX_API_ENABLE_DOCS", True),
            enable_hsts=_env_bool("VOIX_API_ENABLE_HSTS", False),
            trust_proxy_headers=_env_bool("VOIX_API_TRUST_PROXY_HEADERS", False),
        )

    def __post_init__(self) -> None:
        if not isinstance(self.storage_dir, Path):
            object.__setattr__(self, "storage_dir", Path(self.storage_dir))
        if not self.api_key and not self.allow_insecure:
            raise ValueError(
                "VOIX_API_KEY is required. Set a strong key of at least 16 "
                "characters, or set VOIX_API_ALLOW_INSECURE=1 for local "
                "development only."
            )
        if self.api_key is not None and len(self.api_key) < 16:
            raise ValueError("VOIX_API_KEY must be at least 16 characters.")
        if self.max_upload_bytes <= 0:
            raise ValueError("max_upload_bytes must be positive.")
        if self.max_text_chars <= 0:
            raise ValueError("max_text_chars must be positive.")
        if not 0 < self.min_image_dimension <= self.max_image_dimension:
            raise ValueError("image dimension bounds are invalid.")
        if not 0 < self.max_output_dimension:
            raise ValueError("max_output_dimension must be positive.")
        if self.max_active_jobs <= 0:
            raise ValueError("max_active_jobs must be positive.")
        if self.job_ttl_seconds <= 0:
            raise ValueError("job_ttl_seconds must be positive.")
        if self.janitor_interval_seconds <= 0:
            raise ValueError("janitor_interval_seconds must be positive.")
        if self.rate_limit_requests < 0:
            raise ValueError("rate_limit_requests cannot be negative.")
        if self.rate_limit_requests > 0 and self.rate_limit_window_seconds <= 0:
            raise ValueError("rate_limit_window_seconds must be positive.")
        if self.candidate_count_default < 1 or self.candidate_count_default > 10:
            raise ValueError("candidate_count_default must be between 1 and 10.")
        if not 0.0 <= self.temperature_default <= 3.0:
            raise ValueError("temperature_default must be between 0 and 3.")
        if self.temperature_default <= 0.001 and self.candidate_count_default != 1:
            raise ValueError(
                "temperature_default 0 requires candidate_count_default 1."
            )
        if self.selection_default not in ("independent", "diverse"):
            raise ValueError("selection_default must be 'independent' or 'diverse'.")
        if not 0 < len(self.consent_version) <= 64:
            raise ValueError("consent_version must be between 1 and 64 characters.")
        if self.watermark_required and not self.watermark_default:
            raise ValueError(
                "watermark_required requires watermark_default to be enabled."
            )
        if "*" in self.allowed_origins:
            raise ValueError(
                "Wildcard CORS origins are not supported. List exact origins in "
                "VOIX_API_CORS_ORIGINS."
            )
