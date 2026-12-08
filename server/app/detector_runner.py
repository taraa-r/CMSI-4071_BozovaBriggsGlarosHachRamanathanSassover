"""Run independent image detectors concurrently with one shared deadline."""

import logging
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from threading import BoundedSemaphore

from .c2pa_check import check_c2pa
from .schemas import C2PAFinding

logger = logging.getLogger("realeye.detectors")

# Both detectors together must finish within this many seconds.
DETECTOR_TIMEOUT_SECONDS = 5
# At most this many checks run at once across all requests; extras return "unavailable".
MAX_ACTIVE_CHECKS = 8

_executor = ThreadPoolExecutor(
    max_workers=MAX_ACTIVE_CHECKS,
    thread_name_prefix="realeye-detector",
)
_slots = BoundedSemaphore(MAX_ACTIVE_CHECKS)


def check_synthid(image_bytes: bytes, mime_type: str) -> str:
    """Placeholder: always "unavailable".

    No authorized programmatic SynthID detector has been connected (SRS 5.5.1.5). Replace this
    function when one is; run_image_detectors already gives it the 5-second limit.

    Args:
        image_bytes: The image file (unused for now).
        mime_type: Its MIME type (unused for now).

    Returns:
        Always "unavailable".
    """
    return "unavailable"


def _submit_detector(detector, image_bytes, mime_type):
    """Start a detector on the shared thread pool if a slot is free.

    Side effect: takes one of the MAX_ACTIVE_CHECKS slots; it is given back when the detector
    finishes, or right away if it could not be started.

    Args:
        detector: A function (image_bytes, mime_type) -> status.
        image_bytes: The image file.
        mime_type: Its MIME type.

    Returns:
        A Future for the detector's status, or None if no slot was free or the pool is shut down.
    """
    # All slots in use: skip this detector rather than wait.
    if not _slots.acquire(blocking=False):
        return None

    def run():
        """Run the detector, then give its slot back even if it failed."""
        try:
            return detector(image_bytes, mime_type)
        finally:
            _slots.release()

    try:
        return _executor.submit(run)
    except RuntimeError:
        _slots.release()
        return None


def _get_result(future, detector_name, deadline):
    """Wait for a detector's status until the shared deadline.

    Args:
        future: The detector's Future, or None if it was not started.
        detector_name: Name used in log messages, such as "C2PA".
        deadline: The time.monotonic() value by which all detectors must finish.

    Returns:
        The detector's status; "unavailable" if it was not started or timed out, and "error"
        if it raised. Timeouts and errors are logged, never raised.
    """
    # A detector that never started has no result.
    if future is None:
        return "unavailable"

    remaining = max(0, deadline - time.monotonic())

    try:
        return future.result(timeout=remaining)
    except FutureTimeoutError:
        logger.warning("%s detector timed out", detector_name)
        future.cancel()
        return "unavailable"
    except Exception:
        logger.exception("%s detector failed", detector_name)
        return "error"


def run_image_detectors(image_bytes: bytes, mime_type: str):
    """Run C2PA and SynthID at the same time, with a shared five-second deadline.

    Args:
        image_bytes: The validated image file.
        mime_type: Its MIME type.

    Returns:
        A tuple (c2pa_finding, synthid_status).
    """
    deadline = time.monotonic() + DETECTOR_TIMEOUT_SECONDS

    c2pa_future = _submit_detector(check_c2pa, image_bytes, mime_type)
    synthid_future = _submit_detector(check_synthid, image_bytes, mime_type)

    c2pa_result = _get_result(c2pa_future, "C2PA", deadline)
    synthid_status = _get_result(synthid_future, "SynthID", deadline)

    # check_c2pa returns a finding; a C2PA check that didn't start, timed out or failed gives a
    # plain status instead.
    if isinstance(c2pa_result, C2PAFinding):
        c2pa = c2pa_result
    else:
        c2pa = C2PAFinding(status=c2pa_result)

    return c2pa, synthid_status
