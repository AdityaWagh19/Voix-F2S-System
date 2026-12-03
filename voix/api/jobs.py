"""In-memory job queue and single synthesis worker.

Synthesis is slow, stateful, and GPU-bound.  This module keeps exactly one
worker, caps the number of active jobs, stores job state in memory, and deletes
face uploads as soon as the synthesis attempt finishes.  It is deliberately not
a durable queue: restarting the API drops job history and the janitor removes
old job directories.
"""

from __future__ import annotations

import copy
import logging
import queue
import re
import shutil
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Protocol, Tuple

from voix.api.config import ApiSettings
from voix.api.errors import (
    AUDIO_NOT_FOUND,
    BACKEND_UNAVAILABLE,
    FACE_NOT_DETECTED,
    JOB_NOT_FOUND,
    JOB_NOT_READY,
    OUT_OF_MEMORY,
    QUEUE_FULL,
    SYNTHESIS_FAILED,
    WATERMARK_UNAVAILABLE,
    ApiError,
)
from voix.service import SynthesisRequest, SynthesisResponse

logger = logging.getLogger("voix.api.jobs")


class SynthesisService(Protocol):
    """The subset of :class:`voix.service.VoixService` the API needs."""

    def preflight(self, request: Optional[SynthesisRequest] = None) -> Dict[str, Any]:
        ...

    def synthesize(
        self,
        request: SynthesisRequest,
        progress_callback: Any = None,
    ) -> SynthesisResponse:
        ...

    def get_capabilities(self) -> Dict[str, Any]:
        ...


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: Optional[datetime]) -> Optional[str]:
    if value is None:
        return None
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass
class Job:
    """Private job state.  Never serialized directly."""

    id: str
    job_dir: Path
    face_path: Path
    synthesis_request: Optional[SynthesisRequest]
    request_summary: Dict[str, Any]
    created_at: datetime
    status: str = "queued"
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    progress: Dict[str, Any] = field(
        default_factory=lambda: {
            "stage": "queued",
            "message": "Waiting for the synthesis worker.",
            "current": None,
            "total": None,
        }
    )
    result: Optional[Dict[str, Any]] = None
    error: Optional[Dict[str, str]] = None
    audio_paths: Dict[int, Path] = field(default_factory=dict)
    cancel_requested: bool = False


class JobManager:
    """Queue, worker, TTL cleanup, and response shaping for synthesis jobs."""

    def __init__(self, settings: ApiSettings, service: SynthesisService) -> None:
        self.settings = settings
        self._service = service
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.RLock()
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._stop = threading.Event()
        self._start_lock = threading.Lock()
        self._worker: Optional[threading.Thread] = None
        self._janitor: Optional[threading.Thread] = None
        self._storage_ready = False

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        """Start the worker and janitor.  Safe to call more than once."""
        with self._start_lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self.settings.storage_dir.mkdir(parents=True, exist_ok=True)
            if not self._storage_ready:
                self._cleanup_orphans()
                self._storage_ready = True
            self._stop.clear()
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="voix-synthesis-worker",
                daemon=True,
            )
            self._janitor = threading.Thread(
                target=self._janitor_loop,
                name="voix-api-janitor",
                daemon=True,
            )
            self._worker.start()
            self._janitor.start()

    def shutdown(self, timeout: float = 10.0) -> None:
        """Request a clean stop.  Does not delete completed job files."""
        self._stop.set()
        self._queue.put(None)
        worker = self._worker
        janitor = self._janitor
        if worker is not None:
            worker.join(timeout=timeout)
        if janitor is not None:
            janitor.join(timeout=timeout)
        self._worker = None
        self._janitor = None

    def _cleanup_orphans(self) -> None:
        root = self.settings.storage_dir
        if not root.is_dir():
            return
        cutoff = _utcnow().timestamp() - self.settings.job_ttl_seconds
        for entry in root.iterdir():
            try:
                if entry.is_dir() and entry.stat().st_mtime < cutoff:
                    shutil.rmtree(entry, ignore_errors=True)
            except OSError:
                logger.warning("could not inspect orphan job directory", exc_info=True)

    # ------------------------------------------------------------------ public API
    def allocate_job_dir(self) -> Tuple[str, Path]:
        """Reserve a fresh job id and directory before upload validation."""
        job_id = uuid.uuid4().hex
        job_dir = self.settings.storage_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=False)
        return job_id, job_dir

    def discard_job_dir(self, job_dir: Path) -> None:
        shutil.rmtree(job_dir, ignore_errors=True)

    def submit(
        self,
        *,
        job_id: str,
        job_dir: Path,
        face_path: Path,
        synthesis_request: SynthesisRequest,
        request_summary: Dict[str, Any],
    ) -> Job:
        """Insert a validated job and wake the worker."""
        with self._lock:
            active = sum(
                1
                for job in self._jobs.values()
                if job.status in {"queued", "running"}
            )
            if active >= self.settings.max_active_jobs:
                raise ApiError(
                    503,
                    QUEUE_FULL,
                    "The synthesis queue is full. Try again shortly.",
                    headers={"Retry-After": "5"},
                )
            job = Job(
                id=job_id,
                job_dir=job_dir,
                face_path=face_path,
                synthesis_request=synthesis_request,
                request_summary=request_summary,
                created_at=_utcnow(),
            )
            self._jobs[job_id] = job

        self.start()
        self._queue.put(job_id)
        logger.info("job %s queued", job_id)
        return job

    def get_job(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise ApiError(
                    404,
                    JOB_NOT_FOUND,
                    "The requested job was not found or has expired.",
                )
            return self._snapshot(job)

    def resolve_audio(self, job_id: str, index: int) -> Tuple[Path, str]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise ApiError(
                    404,
                    JOB_NOT_FOUND,
                    "The requested job was not found or has expired.",
                )
            if job.status != "succeeded":
                raise ApiError(
                    409,
                    JOB_NOT_READY,
                    f"Audio is not available while the job is {job.status}.",
                )
            path = job.audio_paths.get(index)
            if index < 1 or path is None or not path.is_file():
                raise ApiError(
                    404,
                    AUDIO_NOT_FOUND,
                    "The requested audio candidate was not found.",
                )
            return path, f"voix_candidate_{index}.wav"

    def delete_job(self, job_id: str) -> None:
        """Cancel a queued/running job or delete a finished one."""
        cleanup_now: Optional[Path] = None
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise ApiError(
                    404,
                    JOB_NOT_FOUND,
                    "The requested job was not found or has expired.",
                )
            job.cancel_requested = True
            was_running = job.status == "running"
            del self._jobs[job_id]
            if not was_running:
                cleanup_now = job.job_dir
        if cleanup_now is not None:
            shutil.rmtree(cleanup_now, ignore_errors=True)
        logger.info("job %s deleted", job_id)

    def queue_stats(self) -> Dict[str, Any]:
        with self._lock:
            queued = sum(1 for job in self._jobs.values() if job.status == "queued")
            running_count = sum(
                1 for job in self._jobs.values() if job.status == "running"
            )
            active = queued + running_count
        worker = self._worker
        return {
            "queued": queued,
            "running": running_count > 0,
            "capacity": max(0, self.settings.max_active_jobs - active),
            "worker_alive": bool(worker is not None and worker.is_alive()),
        }

    # ------------------------------------------------------------------ worker
    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            try:
                job_id = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                if job_id is not None:
                    self._run_job(job_id)
            except Exception:  # noqa: BLE001 - a job must never kill the worker
                logger.exception("unexpected worker error for job %s", job_id)
            finally:
                self._queue.task_done()

    def _run_job(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            if job.cancel_requested or job.status != "queued":
                return
            job.status = "running"
            job.started_at = _utcnow()
            job.progress = {
                "stage": "starting",
                "message": "Loading the synthesis pipeline.",
                "current": None,
                "total": None,
            }
            request = job.synthesis_request

        logger.info("job %s started", job_id)
        try:
            response = self._service.synthesize(
                request,
                progress_callback=lambda message: self._set_progress(
                    job_id, str(message)
                ),
            )
            response.save_all(job.job_dir)
            result = self._build_result(job_id, response)
            audio_paths = {
                candidate.index: Path(candidate.file_path)
                for candidate in response.candidates
                if candidate.file_path and Path(candidate.file_path).is_file()
            }
            if len(audio_paths) != len(response.candidates):
                raise RuntimeError("One or more synthesized candidates were not saved.")

            with self._lock:
                current = self._jobs.get(job_id)
                if current is not job or job.cancel_requested:
                    shutil.rmtree(job.job_dir, ignore_errors=True)
                    return
                job.audio_paths = audio_paths
                job.result = result
                job.status = "succeeded"
                job.finished_at = _utcnow()
                job.progress = {
                    "stage": "complete",
                    "message": "Synthesis complete.",
                    "current": len(response.candidates),
                    "total": len(response.candidates),
                }
                self._remove_file(job.face_path)
                job.synthesis_request = None
            logger.info("job %s succeeded", job_id)
        except Exception as exc:  # noqa: BLE001 - map to a stable public error
            logger.exception("job %s failed (%s)", job_id, type(exc).__name__)
            code, message = classify_synthesis_error(exc)
            with self._lock:
                current = self._jobs.get(job_id)
                if current is not job or job.cancel_requested:
                    shutil.rmtree(job.job_dir, ignore_errors=True)
                    return
                job.status = "failed"
                job.finished_at = _utcnow()
                job.error = {"code": code, "message": message}
                job.progress = {
                    "stage": "failed",
                    "message": message,
                    "current": None,
                    "total": None,
                }
                # On failure there is nothing to retrieve: remove face and partial audio.
                shutil.rmtree(job.job_dir, ignore_errors=True)
                job.synthesis_request = None
            logger.info("job %s failed with code %s", job_id, code)

    def _set_progress(self, job_id: str, raw_message: str) -> None:
        stage, message, current, total = parse_progress_message(raw_message)
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status != "running" or job.cancel_requested:
                return
            job.progress = {
                "stage": stage,
                "message": message,
                "current": current,
                "total": total,
            }

    # ------------------------------------------------------------------ shaping
    def _snapshot(self, job: Job) -> Dict[str, Any]:
        return {
            "job_id": job.id,
            "status": job.status,
            "created_at": _iso(job.created_at),
            "started_at": _iso(job.started_at),
            "finished_at": _iso(job.finished_at),
            "progress": copy.deepcopy(job.progress),
            "request": copy.deepcopy(job.request_summary),
            "result": copy.deepcopy(job.result),
            "error": copy.deepcopy(job.error),
        }

    @staticmethod
    def _build_result(job_id: str, response: SynthesisResponse) -> Dict[str, Any]:
        candidates = []
        warnings = set()
        for candidate in response.candidates:
            audio_url = f"/api/v1/jobs/{job_id}/audio/{candidate.index}"
            candidates.append(
                {
                    "index": candidate.index,
                    "duration_seconds": round(float(candidate.duration_seconds), 3),
                    "sample_rate": int(candidate.sample_rate),
                    "audio_url": audio_url,
                    "download_url": f"{audio_url}?download=1",
                    "is_watermarked": bool(candidate.is_watermarked),
                    "watermark_status": candidate.watermark_status or "disabled",
                    "backend": candidate.backend or "unknown",
                    "f0_mean_hz": round(float(candidate.f0_mean_hz), 1),
                    "rms_energy": round(float(candidate.rms_energy), 4),
                    "peak_amplitude": round(float(candidate.peak_amplitude), 4),
                }
            )
            if candidate.backend == "fallback":
                warnings.add("formant_fallback")
            if candidate.watermark_status not in {"embedded", "disabled"}:
                warnings.add("watermark_status_unknown")

        if response.fallback_reason:
            warnings.add("cpu_fallback")

        return {
            "latency_seconds": round(float(response.latency_seconds), 3),
            "execution_device": str(response.execution_device or "unknown"),
            "fallback": "cuda_oom_cpu" if response.fallback_reason else None,
            "warnings": sorted(warnings),
            "candidates": candidates,
        }

    @staticmethod
    def _remove_file(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.warning("could not remove private upload", exc_info=True)

    # ------------------------------------------------------------------ janitor
    def _janitor_loop(self) -> None:
        interval = max(1, self.settings.janitor_interval_seconds)
        while not self._stop.wait(interval):
            try:
                self.expire_stale_jobs()
            except Exception:  # noqa: BLE001
                logger.exception("janitor failed")

    def expire_stale_jobs(self) -> int:
        """Remove finished jobs past their TTL and stale queued jobs."""
        now = _utcnow()
        ttl = timedelta(seconds=self.settings.job_ttl_seconds)
        cleanup: list[Path] = []
        with self._lock:
            for job_id, job in list(self._jobs.items()):
                if job.status == "running":
                    continue
                expired = False
                if job.status == "queued":
                    expired = now - job.created_at >= ttl
                elif job.finished_at is not None:
                    expired = now - job.finished_at >= ttl
                if expired:
                    job.cancel_requested = True
                    cleanup.append(job.job_dir)
                    del self._jobs[job_id]
        for path in cleanup:
            shutil.rmtree(path, ignore_errors=True)
        if cleanup:
            logger.info("expired %d job(s)", len(cleanup))
        return len(cleanup)


def parse_progress_message(raw_message: str) -> Tuple[str, str, Optional[int], Optional[int]]:
    """Translate a pipeline progress string into a stable API progress object."""
    message = " ".join(str(raw_message).split())[:200]
    lower = message.lower()

    match = re.search(r"candidate\s+(\d+)\s*/\s*(\d+)", lower)
    if match:
        current = int(match.group(1))
        total = int(match.group(2))
        if "watermark" in lower:
            stage = "watermarking"
        elif "synthesized" in lower:
            stage = "candidate_ready"
        else:
            stage = "synthesis"
        return stage, message, current, total

    if "preparing face" in lower:
        return "face_analysis", message, None, None
    if "mapped" in lower:
        return "voice_mapping", message, None, None
    if "out of memory" in lower:
        return "cpu_fallback", message, None, None
    if "complete" in lower:
        return "finalizing", message, None, None
    return "working", message, None, None


def classify_synthesis_error(exc: BaseException) -> Tuple[str, str]:
    """Map an internal exception to a stable public code and safe message."""
    text = str(exc).lower()
    if "no face detected" in text:
        return FACE_NOT_DETECTED, "No face was detected in the uploaded image."
    if "out of memory" in text or "allocation on device" in text:
        return OUT_OF_MEMORY, "The synthesis device ran out of memory."
    if "watermark" in text and ("fail" in text or "required" in text):
        return WATERMARK_UNAVAILABLE, "The requested watermark could not be applied."
    if isinstance(exc, FileNotFoundError) or "not installed" in text or "no module named" in text:
        return BACKEND_UNAVAILABLE, "A required model or backend is unavailable."
    return SYNTHESIS_FAILED, "Synthesis failed. Please try again."
