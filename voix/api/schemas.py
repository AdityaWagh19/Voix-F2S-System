"""Pydantic response models for the VOIX API.

These models define the public contract in ``/openapi.json``.  They deliberately
omit internal fields such as the face path, waveform arrays, and saved file
paths.
"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

JobStatus = Literal["queued", "running", "succeeded", "failed"]


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str


class ErrorResponse(BaseModel):
    error: ErrorDetail


class QueueStats(BaseModel):
    queued: int = Field(ge=0)
    running: bool
    capacity: int = Field(ge=0)
    worker_alive: bool


class HealthChecks(BaseModel):
    artifacts: bool
    tts_backend: bool
    tts_cache: bool
    watermarker: bool
    watermark_cache: bool


class HealthResponse(BaseModel):
    status: Literal["ready", "degraded", "not_ready"]
    ready: bool
    device: str
    version: str
    checks: HealthChecks
    warnings: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
    queue: QueueStats


class IntBounds(BaseModel):
    min: int
    max: int
    default: int


class FloatBounds(BaseModel):
    min: float
    max: float
    default: float


class UploadLimits(BaseModel):
    max_mb: float
    formats: List[str]
    min_dimension: int
    max_dimension: int


class TextLimits(BaseModel):
    max_chars: int


class AudioFormat(BaseModel):
    format: str
    sample_rate: int


class WatermarkCapability(BaseModel):
    available: bool
    cached: bool
    default: bool
    required: bool


class ConsentInfo(BaseModel):
    required: bool
    version: str


class ModePreset(BaseModel):
    temperature: float
    num_voices: int
    selection: str


class CapabilitiesResponse(BaseModel):
    identity_path: str
    candidate_count: IntBounds
    temperature: FloatBounds
    selection: List[str]
    watermark: WatermarkCapability
    text: TextLimits
    upload: UploadLimits
    audio: AudioFormat
    modes: Dict[str, ModePreset]
    consent: ConsentInfo


class Progress(BaseModel):
    stage: str
    message: str
    current: Optional[int] = None
    total: Optional[int] = None


class RequestSummary(BaseModel):
    num_voices: int
    temperature: float
    selection: str
    seed: Optional[int] = None
    watermark: bool
    text_length: int
    consent_version: str


class CandidateSummary(BaseModel):
    index: int
    duration_seconds: float
    sample_rate: int
    audio_url: str
    download_url: str
    is_watermarked: bool
    watermark_status: str
    backend: str
    f0_mean_hz: float
    rms_energy: float
    peak_amplitude: float


class JobResult(BaseModel):
    latency_seconds: float
    execution_device: str
    fallback: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)
    candidates: List[CandidateSummary] = Field(default_factory=list)


class JobError(BaseModel):
    code: str
    message: str


class JobStatusResponse(BaseModel):
    job_id: str
    status: JobStatus
    created_at: str
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    progress: Progress
    request: RequestSummary
    result: Optional[JobResult] = None
    error: Optional[JobError] = None


class JobCreatedResponse(BaseModel):
    job_id: str
    status: JobStatus
    created_at: str
    poll_url: str
