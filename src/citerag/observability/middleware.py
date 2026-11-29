import logging
import time
import uuid

from fastapi import FastAPI, Request

logger = logging.getLogger("citerag.request")


def add_request_logging(app: FastAPI) -> None:
    """Log method, path, status and latency for every request, with a request id header."""

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "%s %s -> %s in %.1f ms [%s]",
            request.method, request.url.path, response.status_code, elapsed_ms, request_id,
        )
        return response
