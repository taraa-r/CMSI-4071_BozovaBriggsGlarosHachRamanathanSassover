"""Sign test images with C2PA Content Credentials, using a throwaway test certificate.

Real trusted signers can't be used in tests, so make_test_signer creates a test root certificate
and a signing certificate under it. A test that adds the root to the trust list (trust_test_root)
gets "trusted" credentials, just like a real camera or AI generator on the trust list.
"""

import datetime
import io

from c2pa import Builder, C2paSignerInfo, C2paSigningAlg, Signer
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from PIL import Image

IPTC = "http://cv.iptc.org/newscodes/digitalsourcetype/"
VALID_DAYS = 30
INGREDIENT_LABEL = "original"


def _name(common_name: str) -> x509.Name:
    """A certificate subject for the tests."""
    return x509.Name(
        [
            x509.NameAttribute(NameOID.COMMON_NAME, common_name),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "RealEye Tests"),
        ]
    )


def _pem(certificate: x509.Certificate) -> bytes:
    """A certificate in PEM form."""
    return certificate.public_bytes(serialization.Encoding.PEM)


def _validity() -> tuple[datetime.datetime, datetime.datetime]:
    """The validity period of the test certificates: from yesterday to VALID_DAYS from now."""
    now = datetime.datetime.now(datetime.UTC)
    return now - datetime.timedelta(days=1), now + datetime.timedelta(days=VALID_DAYS)


def _make_root(root_key: ec.EllipticCurvePrivateKey) -> x509.Certificate:
    """Create a self-signed test root certificate that may sign other certificates.

    Args:
        root_key: The root's private key.

    Returns:
        The root certificate.
    """
    start, end = _validity()
    return (
        x509.CertificateBuilder()
        .subject_name(_name("RealEye Test Root"))
        .issuer_name(_name("RealEye Test Root"))
        .public_key(root_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(start)
        .not_valid_after(end)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(False, False, False, False, False, True, True, False, False),
            critical=True,
        )
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(root_key.public_key()), critical=False
        )
        .sign(root_key, hashes.SHA256())
    )


def _make_signing_certificate(
    key: ec.EllipticCurvePrivateKey,
    root: x509.Certificate,
    root_key: ec.EllipticCurvePrivateKey,
) -> x509.Certificate:
    """Create a test certificate for signing Content Credentials, issued by the test root.

    Args:
        key: The signing certificate's private key.
        root: The root certificate that issues it.
        root_key: The root's private key.

    Returns:
        The signing certificate.
    """
    start, end = _validity()
    return (
        x509.CertificateBuilder()
        .subject_name(_name("RealEye Test Signer"))
        .issuer_name(root.subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(start)
        .not_valid_after(end)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(True, False, False, False, False, False, False, False, False),
            critical=True,
        )
        .add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.EMAIL_PROTECTION]), critical=False
        )
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(root_key.public_key()),
            critical=False,
        )
        .sign(root_key, hashes.SHA256())
    )


def make_test_signer() -> tuple[C2paSignerInfo, str]:
    """Create a test root certificate and a signing certificate under it.

    Returns:
        (signer_info, root_pem): what Builder needs to sign, and the root to put on the trust list.
    """
    root_key = ec.generate_private_key(ec.SECP256R1())
    root = _make_root(root_key)
    key = ec.generate_private_key(ec.SECP256R1())
    signing = _make_signing_certificate(key, root, root_key)

    private_key = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    info = C2paSignerInfo(
        alg=C2paSigningAlg.ES256,
        sign_cert=_pem(signing) + _pem(root),
        private_key=private_key,
        ta_url=None,
    )
    return info, _pem(root).decode()


def plain_jpeg(size=(320, 300)) -> bytes:
    """A JPEG with no credentials."""
    output = io.BytesIO()
    Image.new("RGB", size, (90, 140, 200)).save(output, "JPEG")
    return output.getvalue()


def sign_image(
    signer_info: C2paSignerInfo,
    source_type: str | None,
    image: bytes | None = None,
    ingredient: bytes | None = None,
) -> bytes:
    """Attach signed Content Credentials to a JPEG.

    Args:
        signer_info: From make_test_signer.
        source_type: The IPTC source type code for the action. A "created" action must have one;
            an "opened" action (an edit) may have None.
        image: The JPEG to sign; a plain one if None.
        ingredient: A signed JPEG this image was edited from; when given, the action is
            "opened" (an edit) instead of "created".

    Returns:
        The signed JPEG.
    """
    action = {"action": "c2pa.opened" if ingredient else "c2pa.created"}
    if ingredient is not None:
        action["parameters"] = {"ingredientIds": [INGREDIENT_LABEL]}
    if source_type is not None:
        action["digitalSourceType"] = IPTC + source_type
    manifest = {
        "claim_generator_info": [{"name": "realeye-tests", "version": "1"}],
        "title": "test.jpg",
        "assertions": [{"label": "c2pa.actions.v2", "data": {"actions": [action]}}],
    }

    output = io.BytesIO()
    with Signer.from_info(signer_info) as signer, Builder(manifest) as builder:
        if ingredient is not None:
            builder.add_ingredient_from_stream(
                {"title": "original.jpg", "relationship": "parentOf", "label": INGREDIENT_LABEL},
                "image/jpeg",
                io.BytesIO(ingredient),
            )
        builder.sign(signer, "image/jpeg", io.BytesIO(image or plain_jpeg()), output)
    return output.getvalue()
