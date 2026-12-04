"""Error responses for the RealEye API: the request size limit and the exception handlers.

Every error uses the same JSON shape from docs/api-contract.md:
    {"error": {"code": "<machine-readable code>", "message": "<text for people>"}}
"""

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

# Largest POST /analyze body accepted (SRS 5.3.3.68).
MAX_REQUEST_BYTES = 16 * 1024 * 1024


def error_response(status: int, code: str, message: str) -> JSONResponse:
    """Build an error response in the contract's format."""
    return JSONResponse(
        status_code=status,
        content={
            "error": {
                "code": code,
                "message": message,
            }
        },
    )


class RequestBodyTooLarge(Exception):
    """Raised while reading a request body once it passes MAX_REQUEST_BYTES."""


async def request_size_limit(request: Request, call_next):
    """Reject POST /analyze bodies larger than 16 MiB with HTTP 413 (SRS 5.3.3.68).

    A Content-Length header over the limit is rejected before the body is read. Bodies without
    an honest Content-Length are counted while they are read, and rejected once they pass it.
    """
    if request.url.path != "/analyze" or request.method != "POST":
        return await call_next(request)

    content_length = request.headers.get("content-length")

    if content_length:
        try:
            if int(content_length) > MAX_REQUEST_BYTES:
                return error_response(
                    413,
                    "request_too_large",
                    "Request body exceeds the 16 MiB limit.",
                )
        except ValueError:
            return error_response(
                400,
                "invalid_request",
                "Invalid Content-Length header.",
            )

    received = 0
    original_receive = request.receive

    async def limited_receive():
        # Count body bytes as they arrive and stop once the limit is passed.
        nonlocal received
        message = await original_receive()

        if message["type"] == "http.request":
            received += len(message.get("body", b""))
            if received > MAX_REQUEST_BYTES:
                raise RequestBodyTooLarge()

        return message

    request._receive = limited_receive

    try:
        return await call_next(request)
    except RequestBodyTooLarge:
        return error_response(
            413,
            "request_too_large",
            "Request body exceeds the 16 MiB limit.",
        )


async def request_body_too_large(request: Request, exc: RequestBodyTooLarge):
    """Return 413 if the size limit is passed inside a route instead of the middleware."""
    return error_response(
        413,
        "request_too_large",
        "Request body exceeds the 16 MiB limit.",
    )


def validation_error(request: Request, exc: RequestValidationError):
    """Return 422 in the contract's error format instead of FastAPI's default shape.

    The message names the first invalid field, e.g. "items.0: Value error, ...".
    """
    first = exc.errors()[0]
    field = ".".join(str(part) for part in first["loc"] if part != "body")
    return error_response(
        422,
        "invalid_request",
        f"{field}: {first['msg']}",
    )


def unexpected_error(_request: Request, _exc: Exception):
    """Log any unhandled error and return a generic 500, without details for the client."""
    _ = (_request, _exc)
    logging.getLogger("realeye").exception("Unhandled API error")
    return error_response(500, "server_error", "The RealEye server encountered an error.")


def register_error_handling(app: FastAPI) -> None:
    """Add the size-limit middleware and the exception handlers to the app."""
    app.middleware("http")(request_size_limit)
    app.add_exception_handler(RequestBodyTooLarge, request_body_too_large)
    app.add_exception_handler(RequestValidationError, validation_error)
    app.add_exception_handler(Exception, unexpected_error)
