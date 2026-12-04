"""Per-IP rate limiting for the RealEye API (SRS 5.3.3.73)."""

import math
import threading
import time
from collections import defaultdict, deque
from http import HTTPStatus

from fastapi import Request
from fastapi.responses import JSONResponse

# SRS 5.3.3.73: at most 60 requests per minute from one IP address.
MAX_REQUESTS = 60
WINDOW_SECONDS = 60

# Shortest wait, in seconds, that a 429 response tells the client to wait.
MIN_RETRY_AFTER_SECONDS = 1

# In-memory request history for each client IP: the times of its recent requests, oldest first.
_requests = defaultdict(deque)
_lock = threading.Lock()


def check_rate_limit(request: Request):
    """Allow at most 60 requests per rolling 60-second window for each client IP address.

    Side effect: records this request's time in the module's request history, and forgets
    requests older than the window.

    Args:
        request: The incoming request. Its client address identifies the caller.

    Returns:
        None if the request is allowed, otherwise an HTTP 429 response with a Retry-After header.
    """
    client_ip = request.client.host if request.client is not None else "unknown"

    now = time.monotonic()

    with _lock:
        _forget_old_requests(now)

        history = _requests[client_ip]

        # Over the limit: say how long until the oldest request leaves the window.
        if len(history) >= MAX_REQUESTS:
            retry_after = max(
                MIN_RETRY_AFTER_SECONDS,
                math.ceil(WINDOW_SECONDS - (now - history[0])),
            )

            return JSONResponse(
                status_code=HTTPStatus.TOO_MANY_REQUESTS,
                headers={
                    "Retry-After": str(retry_after),
                },
                content={
                    "error": {
                        "code": "rate_limit_exceeded",
                        "message": ("Too many requests. Please try again later."),
                    }
                },
            )

        history.append(now)

    return None


def _forget_old_requests(now: float) -> None:
    """Drop request times older than the window, and IPs with none left, to limit memory use.

    Side effect: changes the module's request history. The caller must hold _lock.

    Args:
        now: The current time.monotonic() value.
    """
    # Check every IP's history; copy the items because emptied IPs are deleted along the way.
    for ip, timestamps in list(_requests.items()):
        # Times are oldest first, so drop from the front until one is inside the window.
        while timestamps and now - timestamps[0] >= WINDOW_SECONDS:
            timestamps.popleft()

        # Forget IPs with no recent requests.
        if not timestamps:
            del _requests[ip]
