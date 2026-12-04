"""Inspect C2PA Content Credentials without saving uploaded images."""

import io
import logging
from pathlib import Path

from c2pa import Context, Reader

logger = logging.getLogger("realeye.c2pa")

# Certificates of signers RealEye trusts (PEM). Credentials from other signers are "unavailable".
TRUST_LIST_PATH = Path(__file__).resolve().parent.parent / "c2pa-trust-list.pem"

# Verify signatures offline: never download remote manifests or certificate status (privacy).
C2PA_SETTINGS = {
    "verify": {
        "verify_after_reading": True,
        "verify_trust": True,
        "remote_manifest_fetch": False,
        "ocsp_fetch": False,
    }
}

# Validation failure code for a credential signed by a certificate not in the trust list.
UNTRUSTED_SIGNER_CODE = "signingCredential.untrusted"

# Name of the error the c2pa library raises when an image has no manifest.
MANIFEST_NOT_FOUND_ERROR = "_C2paManifestNotFound"


def check_c2pa(image_bytes: bytes, mime_type: str) -> str:
    """Inspect an image's C2PA credentials, verifying the signer against the trust list.

    Args:
        image_bytes: The image file.
        mime_type: Its MIME type, such as "image/jpeg".

    Returns:
        "missing_credential" when the image has no C2PA manifest, "invalid_credential" when
        validation failed, "unavailable" when the trust list is missing, the signer is not
        trusted, or the credential is valid (its AI assertion is not read yet), and "error"
        when the library failed. Errors are logged, never raised.
    """
    try:
        settings = {"verify": C2PA_SETTINGS["verify"].copy()}

        # Without the trust list no signer can be trusted, so don't inspect at all.
        if TRUST_LIST_PATH.is_file():
            trust_list = TRUST_LIST_PATH.read_text(encoding="utf-8")

            settings["trust"] = {"trust_anchors": trust_list}
        else:
            logger.warning("C2PA trust list is missing")
            return "unavailable"

        with Context.from_dict(settings) as context:
            with Reader(
                format_or_path=mime_type,
                stream=io.BytesIO(image_bytes),
                context=context,
            ) as reader:
                return credential_status(reader)

    except Exception as exc:
        # The library signals "no manifest" with an exception; any other failure is an error.
        if type(exc).__name__ == MANIFEST_NOT_FOUND_ERROR:
            return "missing_credential"

        logger.warning(
            "C2PA inspection failed: %s",
            type(exc).__name__,
        )
        return "error"


def credential_status(reader: Reader) -> str:
    """Turn the validation results of an opened image into a C2PA status.

    Args:
        reader: A c2pa Reader for the image.

    Returns:
        "missing_credential", "unavailable" or "invalid_credential" (see check_c2pa).
    """
    manifest = reader.get_active_manifest()

    if not manifest:
        return "missing_credential"

    results = reader.get_validation_results() or {}
    active = results.get("activeManifest") or {}

    failures = {item.get("code") for item in active.get("failure", []) if isinstance(item, dict)}

    # An untrusted signer is checked first, so a credential that is both untrusted
    # and tampered with is reported as "unavailable", not "invalid_credential".
    if UNTRUSTED_SIGNER_CODE in failures:
        return "unavailable"

    if failures:
        return "invalid_credential"

    # Not finished yet: the AI assertion inside the manifest is not read, so this
    # check never returns verified_ai_assertion or verified_no_ai_assertion.
    # Even a trusted credential is not automatically
    # evidence that an image was AI-generated.
    # AI assertions must be inspected separately.
    return "unavailable"
