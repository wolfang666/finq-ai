"""Small request-logging middleware for the FinQ AI API."""

import logging
import time
import uuid
from typing import Callable

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger("finqai.api")


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Attach a request id and log basic request timing."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        request_id = uuid.uuid4().hex[:16]
        request.state.request_id = request_id
        started = time.monotonic()

        response = await call_next(request)

        duration_ms = round((time.monotonic() - started) * 1000, 2)
        logger.info(
            "%s %s -> %s (%.2f ms)",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
        )
        response.headers["X-Request-ID"] = request_id
        return response
