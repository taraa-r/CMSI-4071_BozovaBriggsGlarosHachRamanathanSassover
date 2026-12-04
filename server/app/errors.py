"""Error responses for the RealEye API: the request size limit and the exception handlers.

Every error uses the same JSON shape from docs/api-contract.md:
    {"error": {"code": "<machine-readable code>", "message": "<text for people>"}}
"""

import logging
from http import HTTPStatus

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

BYTES_PER_MIB = 1024 * 1024

# Largest POST /analyze body accepted (SRS 5.3.3.68).
MAX_REQUEST_BYTES = 16 * BYTES_PER_MIB
REQUEST_TOO_LARGE_MESSAGE = (
    f"Request body exceeds the {MAX_REQUEST_BYTES // BYTES_PER_MIB} MiB limit."
)


def error_response(status: int, code: str, message: str) -> JSONResponse:
    """Build an error response in the contract's format.

    Args:
        status: The HTTP status code.
        code: The machine-readable error code, such as "no_items".
        message: A sentence for people.

    Returns:
        The JSON response.
    """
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

    Side effect: replaces the request's receive function with one that counts body bytes.

    Args:
        request: The incoming request.
        call_next: Passes the request on to the next layer and returns its response.

    Returns:
        413 for a body over the limit, 400 for a non-numeric Content-Length, otherwise the
        response from the rest of the app.
    """
    # Only POST /analyze has a body worth limiting.
    if request.url.path != "/analyze" or request.method != "POST":
        return await call_next(request)

    content_length = request.headers.get("content-length")

    # Reject early when the declared size is already over the limit.
    if content_length:
        try:
            # Too large: reject without reading the body.
            if int(content_length) > MAX_REQUEST_BYTES:
                return error_response(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    "request_too_large",
                    REQUEST_TOO_LARGE_MESSAGE,
                )
        except ValueError:
            return error_response(
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                "Invalid Content-Length header.",
            )

    received = 0
    original_receive = request.receive

    async def limited_receive():
        """Receive the next part of the body, counting its bytes.

        Returns:
            The ASGI message.

        Raises:
            RequestBodyTooLarge: once the body has passed MAX_REQUEST_BYTES.
        """
        nonlocal received
        message = await original_receive()

        # Only body messages carry bytes to count.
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
            HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            "request_too_large",
            REQUEST_TOO_LARGE_MESSAGE,
        )


async def request_body_too_large(request: Request, exc: RequestBodyTooLarge):
    """Return 413 if the size limit is passed inside a route instead of the middleware.

    Args:
        request: The request (unused).
        exc: The RequestBodyTooLarge error (unused).

    Returns:
        The 413 error response.
    """
    return error_response(
        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
        "request_too_large",
        REQUEST_TOO_LARGE_MESSAGE,
    )


def validation_error(request: Request, exc: RequestValidationError):
    """Return 422 in the contract's error format instead of FastAPI's default shape.

    The message names the first invalid field, e.g. "items.0: Value error, ...".

    Args:
        request: The request (unused).
        exc: FastAPI's validation error, listing what was invalid.

    Returns:
        The 422 error response.
    """
    first = exc.errors()[0]
    field = ".".join(str(part) for part in first["loc"] if part != "body")
    return error_response(
        HTTPStatus.UNPROCESSABLE_ENTITY,
        "invalid_request",
        f"{field}: {first['msg']}",
    )


def unexpected_error(_request: Request, _exc: Exception):
    """Log any unhandled error and return a generic 500, without details for the client.

    Side effect: writes the error and its traceback to the "realeye" log.

    Args:
        _request: The request (unused).
        _exc: The unhandled error (logged from the current exception).

    Returns:
        The 500 error response.
    """
    logging.getLogger("realeye").exception("Unhandled API error")
    return error_response(
        HTTPStatus.INTERNAL_SERVER_ERROR, "server_error", "The RealEye server encountered an error."
    )


def register_error_handling(app: FastAPI) -> None:
    """Add the size-limit middleware and the exception handlers to the app.

    Side effect: changes the app passed in.

    Args:
        app: The FastAPI app.
    """
    app.middleware("http")(request_size_limit)
    app.add_exception_handler(RequestBodyTooLarge, request_body_too_large)
    app.add_exception_handler(RequestValidationError, validation_error)
    app.add_exception_handler(Exception, unexpected_error)
