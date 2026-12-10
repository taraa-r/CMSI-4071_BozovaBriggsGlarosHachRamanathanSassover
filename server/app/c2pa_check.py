"""Inspect C2PA Content Credentials without saving uploaded images."""

import io
import json
import logging
from pathlib import Path

from c2pa import Context, Reader

from .schemas import C2PAFinding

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

# IPTC digital source types (https://cv.iptc.org/newscodes/digitalsourcetype/) that mean
# generative AI made all or part of the image: made with it, edited with it (inpainting,
# outpainting), or combined with elements made by it. "composite" and "virtualRecording" may or
# may not include AI, so they don't count on their own.
AI_SOURCE_TYPES = {
    "trainedAlgorithmicMedia",
    "compositeWithTrainedAlgorithmicMedia",
    "compositeSynthetic",
}


def check_c2pa(image_bytes: bytes, mime_type: str) -> C2PAFinding:
    """Inspect an image's C2PA credentials, verifying the signer against the trust list.

    Args:
        image_bytes: The image file.
        mime_type: Its MIME type, such as "image/jpeg".

    Returns:
        The finding. Its status is "verified_ai_assertion" or "verified_no_ai_assertion" for a
        valid credential from a trusted signer (see credential_finding), "missing_credential"
        when the image has no C2PA manifest, "invalid_credential" when validation failed,
        "unavailable" when the trust list is missing or the signer is not trusted, and "error"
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
            return C2PAFinding(status="unavailable")

        with Context.from_dict(settings) as context:
            with Reader(
                format_or_path=mime_type,
                stream=io.BytesIO(image_bytes),
                context=context,
            ) as reader:
                return credential_finding(reader)

    except Exception as exc:
        # The library signals "no manifest" with an exception; any other failure is an error.
        if type(exc).__name__ == MANIFEST_NOT_FOUND_ERROR:
            return C2PAFinding(status="missing_credential")

        logger.warning(
            "C2PA inspection failed: %s",
            type(exc).__name__,
        )
        return C2PAFinding(status="error")


def credential_finding(reader: Reader) -> C2PAFinding:
    """Turn an opened image's credentials into a C2PA finding.

    A valid credential from a trusted signer is "verified_ai_assertion" when it, or the
    credentials of anything it was made from, gives a generative-AI source type; otherwise it is
    "verified_no_ai_assertion". Either way source_type is the source type the credential gives
    (see source_types), or None when it gives none.

    Args:
        reader: A c2pa Reader for the image.

    Returns:
        The finding (see check_c2pa for the other statuses).
    """
    manifest = reader.get_active_manifest()

    if not manifest:
        return C2PAFinding(status="missing_credential")

    results = reader.get_validation_results() or {}
    active = results.get("activeManifest") or {}

    failures = {item.get("code") for item in active.get("failure", []) if isinstance(item, dict)}

    # An untrusted signer is checked first, so a credential that is both untrusted
    # and tampered with is reported as "unavailable", not "invalid_credential".
    if UNTRUSTED_SIGNER_CODE in failures:
        return C2PAFinding(status="unavailable")

    if failures:
        return C2PAFinding(status="invalid_credential")

    store = json.loads(reader.json())
    found = source_types(store.get("manifests") or {}, store.get("active_manifest"))
    ai_type = next((source_type for source_type in found if source_type in AI_SOURCE_TYPES), None)
    if ai_type is not None:
        return C2PAFinding(status="verified_ai_assertion", source_type=ai_type)

    return C2PAFinding(status="verified_no_ai_assertion", source_type=found[0] if found else None)


def source_types(manifests: dict, active_label: str | None) -> list[str]:
    """List the digital source types in an image's credentials.

    Each action in a manifest's actions assertion can say how the content was made, as an IPTC
    digital source type. The image's own manifest is read first, then the manifests of the
    images it was made from (its ingredients), so an edit of an AI image still shows the AI.

    Args:
        manifests: The manifest store's manifests, by label (from Reader.json()).
        active_label: The label of the image's own manifest.

    Returns:
        The source type codes found, such as "digitalCapture", the image's own first.
    """
    found = []
    seen = set()
    queue = [active_label]

    # Read each manifest once, breadth first from the image's own.
    while queue:
        label = queue.pop(0)
        if label is None or label in seen or label not in manifests:
            continue
        seen.add(label)
        manifest = manifests[label]

        # Collect the source type of each action in the manifest's actions assertions.
        for assertion in manifest.get("assertions") or []:
            if not str(assertion.get("label", "")).startswith("c2pa.actions"):
                continue
            for action in (assertion.get("data") or {}).get("actions") or []:
                value = action.get("digitalSourceType") or (action.get("parameters") or {}).get(
                    "digitalSourceType"
                )
                if isinstance(value, str) and value:
                    found.append(source_type_code(value))

        # Then read the manifests of the images this one was made from.
        queue.extend(
            ingredient.get("active_manifest") for ingredient in manifest.get("ingredients") or []
        )

    return found


def source_type_code(value: str) -> str:
    """Shorten a digital source type to its code.

    Args:
        value: A full IPTC URI ("http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture")
            or just the code.

    Returns:
        The code, such as "digitalCapture".
    """
    return value.rstrip("/").rsplit("/", 1)[-1]
