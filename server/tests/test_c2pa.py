"""Tests for reading how an image was made from its C2PA Content Credentials.

The images are signed with a throwaway test certificate (c2pa_signing.py). The trusted_signer
fixture puts its root on the trust list, the way a real camera or AI generator would be.
"""

import pytest
from c2pa_signing import make_test_signer, plain_jpeg, sign_image
from conftest import FakeImageClassifier, image_item, request_body

from app import c2pa_check
from app.c2pa_check import AI_SOURCE_TYPES, check_c2pa, source_types
from app.schemas import C2PAFinding
from app.warning_rule import C2PA_SOURCE_DESCRIPTIONS, explain_source_type

JPEG = "image/jpeg"


@pytest.fixture(scope="module")
def test_signer():
    """A test signing certificate and its root (slow to make, so shared by the module)."""
    return make_test_signer()


@pytest.fixture
def trusted_signer(test_signer, tmp_path, monkeypatch):
    """The test signer, with its root as the only certificate on the trust list."""
    signer_info, root_pem = test_signer
    trust_list = tmp_path / "trust-list.pem"
    trust_list.write_text(root_pem)
    monkeypatch.setattr(c2pa_check, "TRUST_LIST_PATH", trust_list)
    return signer_info


def test_ai_source_type_is_a_verified_ai_assertion(trusted_signer):
    """Credentials saying generative AI made the image give verified_ai_assertion."""
    finding = check_c2pa(sign_image(trusted_signer, "trainedAlgorithmicMedia"), JPEG)
    assert finding == C2PAFinding(
        status="verified_ai_assertion", source_type="trainedAlgorithmicMedia"
    )


@pytest.mark.parametrize(
    "source_type", ["compositeWithTrainedAlgorithmicMedia", "compositeSynthetic"]
)
def test_partly_ai_source_types_are_ai(trusted_signer, source_type):
    """Images edited with generative AI or including AI-made parts also count as AI."""
    finding = check_c2pa(sign_image(trusted_signer, source_type), JPEG)
    assert finding == C2PAFinding(status="verified_ai_assertion", source_type=source_type)


@pytest.mark.parametrize("source_type", ["composite", "virtualRecording", "computationalCapture"])
def test_maybe_ai_source_types_are_not_ai(trusted_signer, source_type):
    """Source types that don't say generative AI was used are not AI on their own."""
    finding = check_c2pa(sign_image(trusted_signer, source_type), JPEG)
    assert finding == C2PAFinding(status="verified_no_ai_assertion", source_type=source_type)


def test_every_iptc_source_type_has_a_sentence():
    """All 20 IPTC digital source types (3 retired) are explained in plain words."""
    assert len(C2PA_SOURCE_DESCRIPTIONS) == 20
    assert AI_SOURCE_TYPES <= C2PA_SOURCE_DESCRIPTIONS.keys()


def test_camera_photo_is_verified_with_its_source_type(trusted_signer):
    """Credentials saying the image is a camera photo give verified_no_ai_assertion."""
    finding = check_c2pa(sign_image(trusted_signer, "digitalCapture"), JPEG)
    assert finding == C2PAFinding(status="verified_no_ai_assertion", source_type="digitalCapture")


def test_edit_of_an_ai_image_is_still_ai(trusted_signer):
    """An edited image whose original was made by AI is reported as AI."""
    original = sign_image(trusted_signer, "trainedAlgorithmicMedia")
    finding = check_c2pa(sign_image(trusted_signer, "humanEdits", ingredient=original), JPEG)
    assert finding.status == "verified_ai_assertion"
    assert finding.source_type == "trainedAlgorithmicMedia"


def test_edit_of_a_photo_keeps_the_edit_source_type(trusted_signer):
    """An edited camera photo is not AI; the image's own source type is reported."""
    original = sign_image(trusted_signer, "digitalCapture")
    finding = check_c2pa(sign_image(trusted_signer, "minorHumanEdits", ingredient=original), JPEG)
    assert finding == C2PAFinding(status="verified_no_ai_assertion", source_type="minorHumanEdits")


def test_untrusted_signer_is_unavailable(trusted_signer):
    """Credentials from a signer not on the trust list are not trusted, even if they say AI."""
    other_signer, _ = make_test_signer()
    finding = check_c2pa(sign_image(other_signer, "trainedAlgorithmicMedia"), JPEG)
    assert finding == C2PAFinding(status="unavailable")


def test_image_without_credentials_is_missing(trusted_signer):
    """A plain image has no credentials."""
    assert check_c2pa(plain_jpeg(), JPEG) == C2PAFinding(status="missing_credential")


def test_source_types_reads_all_forms_and_ingredients():
    """Full URIs, short codes and the older parameters form are read; ingredients come after."""
    manifests = {
        "edit": {
            "assertions": [
                {
                    "label": "c2pa.actions",
                    "data": {"actions": [{"action": "c2pa.opened"}]},
                },
                {
                    "label": "c2pa.actions.v2",
                    "data": {
                        "actions": [
                            {"action": "c2pa.color_adjustments", "digitalSourceType": "humanEdits"},
                            {
                                "action": "c2pa.placed",
                                "parameters": {
                                    "digitalSourceType": (
                                        "http://cv.iptc.org/newscodes/digitalsourcetype/composite"
                                    )
                                },
                            },
                        ]
                    },
                },
            ],
            "ingredients": [{"active_manifest": "original"}, {"title": "no credentials"}],
        },
        "original": {
            "assertions": [
                {
                    "label": "c2pa.actions.v2",
                    "data": {
                        "actions": [
                            {
                                "action": "c2pa.created",
                                "digitalSourceType": (
                                    "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture"
                                ),
                            }
                        ]
                    },
                }
            ]
        },
    }
    assert source_types(manifests, "edit") == ["humanEdits", "composite", "digitalCapture"]
    assert source_types(manifests, None) == []


@pytest.mark.parametrize(
    ("source_type", "sentence"),
    [
        (
            "digitalCapture",
            "Verified Content Credentials say this image is a photo taken with a camera.",
        ),
        (
            "digitalCreation",
            "Verified Content Credentials say this image was made by a person with digital tools, "
            "without generative AI.",
        ),
        (
            "trainedAlgorithmicMedia",
            "Verified Content Credentials say this image was made by generative AI.",
        ),
        (None, "This image has verified Content Credentials, but they don't say how it was made."),
        (
            "somethingNew",
            "This image has verified Content Credentials with a source type RealEye doesn't "
            "recognize (somethingNew).",
        ),
    ],
)
def test_source_type_sentences(source_type, sentence):
    """Each source type is explained in plain words."""
    finding = C2PAFinding(status="verified_no_ai_assertion", source_type=source_type)
    assert explain_source_type(finding) == sentence


def test_ai_credentials_make_a_warning(trusted_signer, make_client):
    """An image whose credentials say AI is a warning even when the model scores it low."""
    image = sign_image(trusted_signer, "trainedAlgorithmicMedia", image=plain_jpeg())
    with make_client(image_classifier=FakeImageClassifier(estimate=0.3)) as client:
        result = client.post("/analyze", json=request_body(image_item(image))).json()["results"][0]
    assert result["overall_state"] == "warning"
    assert result["warning_evidence"] == ["c2pa"]
    assert result["conflict"] is True
    assert result["c2pa"] == {
        "status": "verified_ai_assertion",
        "source_type": "trainedAlgorithmicMedia",
    }
    assert result["explanation"].endswith(
        "Verified Content Credentials say this image was made by generative AI."
    )
    assert "SynthID" not in result["explanation"]


def test_photo_credentials_are_explained(trusted_signer, make_client):
    """An image whose credentials say it is a camera photo says so in its explanation."""
    image = sign_image(trusted_signer, "digitalCapture", image=plain_jpeg())
    with make_client(image_classifier=FakeImageClassifier(estimate=0.3)) as client:
        result = client.post("/analyze", json=request_body(image_item(image))).json()["results"][0]
    assert result["overall_state"] == "inconclusive"
    assert result["c2pa"] == {"status": "verified_no_ai_assertion", "source_type": "digitalCapture"}
    assert (
        "Verified Content Credentials say this image is a photo taken with a camera."
        in (result["explanation"])
    )
