"""HTTP API layer for VOIX.

The API is intentionally thin: it validates and queues jobs, then exposes the
canonical :class:`voix.service.VoixService` synthesis path.  It never reimplements
face analysis, candidate generation, or TTS.
"""

from voix.api.app import create_app

__all__ = ["create_app"]
