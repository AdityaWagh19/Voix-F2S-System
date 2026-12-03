"""Authentication and rate limiting for the VOIX API."""

from __future__ import annotations

import hashlib
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, Optional

from fastapi import Request

from voix.api.config import ApiSettings
from voix.api.errors import UNAUTHORIZED, ApiError


@dataclass(frozen=True)
class AuthContext:
    """Identity of the caller for a protected request."""

    key_id: str
    client: str


def _client_ip(request: Request, trust_proxy_headers: bool) -> str:
    if trust_proxy_headers:
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            return forwarded.split(",", 1)[0].strip() or "unknown"
    client = request.client
    return client.host if client is not None else "unknown"


def make_auth_dependency(
    settings: ApiSettings,
) -> Callable[[Request], AuthContext]:
    """Build the API-key dependency.

    ``Authorization: Bearer <key>`` is preferred.  ``X-API-Key`` is accepted as
    a convenience for command-line clients.  The comparison is constant-time.
    """

    expected = settings.api_key.encode("utf-8") if settings.api_key else None
    key_id = (
        hashlib.sha256(expected).hexdigest()[:16] if expected is not None else "insecure"
    )

    def require_auth(request: Request) -> AuthContext:
        if expected is None:
            if not settings.allow_insecure:
                raise ApiError(
                    503,
                    "auth_not_configured",
                    "The API key is not configured.",
                )
            return AuthContext(
                key_id=key_id,
                client=_client_ip(request, settings.trust_proxy_headers),
            )

        authorization = request.headers.get("authorization")
        provided: Optional[str] = None
        if authorization is not None:
            scheme, separator, credentials = authorization.partition(" ")
            if separator != " " or scheme.lower() != "bearer" or not credentials.strip():
                raise ApiError(
                    401,
                    UNAUTHORIZED,
                    "Use 'Authorization: Bearer <api-key>'.",
                    headers={"WWW-Authenticate": "Bearer"},
                )
            provided = credentials.strip()
        else:
            header_key = request.headers.get("x-api-key")
            if header_key is not None:
                provided = header_key.strip()

        if provided is None or not secrets.compare_digest(
            provided.encode("utf-8"), expected
        ):
            raise ApiError(
                401,
                UNAUTHORIZED,
                "A valid API key is required.",
                headers={"WWW-Authenticate": "Bearer"},
            )

        return AuthContext(
            key_id=key_id,
            client=_client_ip(request, settings.trust_proxy_headers),
        )

    return require_auth


class SlidingWindowRateLimiter:
    """Small in-memory rate limiter for job creation.

    The API is designed for one process and one worker.  A distributed
    deployment should put rate limiting in the reverse proxy or a shared store.
    """

    def __init__(self, limit: int, window_seconds: float) -> None:
        self.limit = max(0, int(limit))
        self.window_seconds = max(0.0, float(window_seconds))
        self._events: Dict[str, Deque[float]] = {}
        self._lock = threading.Lock()

    def hit(self, key: str) -> Optional[float]:
        """Record an attempt and return ``None`` or seconds until retry."""
        if self.limit <= 0 or self.window_seconds <= 0:
            return None

        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            events = self._events.setdefault(key, deque())
            while events and events[0] <= cutoff:
                events.popleft()
            if len(events) >= self.limit:
                retry_after = max(0.0, events[0] + self.window_seconds - now)
                return retry_after
            events.append(now)
            if len(self._events) > 10_000:
                self._events = {
                    item_key: queue
                    for item_key, queue in self._events.items()
                    if queue and queue[-1] > cutoff
                }
            return None
