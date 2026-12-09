"""End-to-end tests for GET /health and POST /analyze."""

from conftest import (
    ENGLISH,
    SPANISH,
    FakeClassifier,
    FakeImageClassifier,
    image_bytes,
    image_item,
    request_body,
)

# Large enough for the image model (at least 288 px on the shorter side).
LARGE = (320, 300)


def test_health_reports_the_loaded_models(client):
    """GET /health names the loaded models and the rule version."""
    body = client.get("/health").json()
    assert body == {
        "status": "ok",
        "model_loaded": True,
        "model_version": "fake-model",
        "image_model_loaded": True,
        "image_model_version": "fake-image-model",
        "rule_version": "rule-1.3",
    }


def test_health_without_models(make_client):
    """GET /health still answers when no model is loaded."""
    with make_client(None, None) as client:
        body = client.get("/health").json()
    assert body["model_loaded"] is False
    assert body["model_version"] is None
    assert body["image_model_loaded"] is False
    assert body["image_model_version"] is None


def test_english_text_above_the_cutoff_is_a_warning(client):
    """An English text scored above the cutoff gets a classifier warning."""
    response = client.post("/analyze", json=request_body({"type": "text", "text": ENGLISH}))
    assert response.status_code == 200
    result = response.json()["results"][0]
    assert result["overall_state"] == "warning"
    assert result["warning_evidence"] == ["classifier"]
    assert result["classifier"]["status"] == "completed"
    assert result["c2pa"]["status"] == "not_applicable"
    assert result["explanation"] == "The model estimate (90%) is at or above the AI cutoff (80%)."


def test_english_text_below_the_cutoff_is_inconclusive(make_client):
    """An English text scored below the cutoff is inconclusive."""
    with make_client(FakeClassifier(estimate=0.3)) as client:
        response = client.post("/analyze", json=request_body({"type": "text", "text": ENGLISH}))
    result = response.json()["results"][0]
    assert result["overall_state"] == "inconclusive"
    assert result["warning_evidence"] == []


def test_short_and_non_english_text_are_unsupported_in_a_mixed_batch(client):
    """Short and non-English texts get "unsupported" with a reason; the batch still succeeds."""
    body = request_body(
        {"type": "text", "text": ENGLISH},
        {"type": "text", "text": "Too short."},
        {"type": "text", "text": SPANISH},
    )
    results = client.post("/analyze", json=body).json()["results"]
    assert [result["classifier"]["status"] for result in results] == [
        "completed",
        "unsupported",
        "unsupported",
    ]
    assert [result["classifier"]["reason"] for result in results] == [None, "length", "language"]
    assert results[1]["overall_state"] == "unable_to_analyze"


def test_request_with_nothing_analyzable_is_rejected(client):
    """SRS 5.3.3.19: error when no item in the request could be analyzed."""
    response = client.post("/analyze", json=request_body({"type": "text", "text": SPANISH}))
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "no_analyzable_items"


def test_missing_model_makes_text_unanalyzable(make_client):
    """Without a text model, a text-only request gets 503 model_unavailable, in any language."""
    with make_client(None) as client:
        for text in (ENGLISH, SPANISH):
            response = client.post("/analyze", json=request_body({"type": "text", "text": text}))
            assert response.status_code == 503
            assert response.json()["error"]["code"] == "model_unavailable"


def test_empty_request_is_rejected(client):
    """A request with no items gets 400 no_items (SRS 5.3.3.3)."""
    response = client.post("/analyze", json=request_body())
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "no_items"


def test_more_than_ten_items_is_rejected(client):
    """More than 10 items gets 422 (SRS 5.3.3.69)."""
    body = request_body(*[{"type": "text", "text": ENGLISH}] * 11)
    response = client.post("/analyze", json=body)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"


def test_items_must_carry_their_content(client):
    """Text items need text; image items need image_base64 and mime_type."""
    # Each kind of item without its content is rejected with its own message.
    for item, message in [
        ({"type": "text"}, "Text items must include non-empty text."),
        ({"type": "image", "mime_type": "image/png"}, "Image items must include image_base64."),
        ({"type": "image", "image_base64": "aa"}, "Image items must include mime_type."),
    ]:
        response = client.post("/analyze", json=request_body(item))
        assert response.status_code == 422
        assert message in response.json()["error"]["message"]


def test_body_over_16_mib_is_rejected(client):
    """SRS 5.3.3.68."""
    response = client.post(
        "/analyze",
        content=b'{"a":"' + b"x" * (16 * 1024 * 1024) + b'"}',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "request_too_large"


def test_image_below_the_cutoff_is_inconclusive(client):
    """A large image scored below the cutoff, with no C2PA credentials, is inconclusive."""
    response = client.post("/analyze", json=request_body(image_item(image_bytes(size=LARGE))))
    assert response.status_code == 200
    result = response.json()["results"][0]
    assert result["overall_state"] == "inconclusive"
    assert result["classifier"] == {
        "status": "completed",
        "estimate": 0.3,
        "estimate_kind": "model_estimate",
        "label": "human",
        "threshold": 0.6205,
        "model_version": "fake-image-model",
        "reason": None,
        "analyzed_chars": None,
        "total_chars": None,
    }
    assert result["c2pa"]["status"] == "missing_credential"
    assert result["synthid"]["status"] == "unavailable"
    assert result["explanation"] == (
        "The model estimate (30%) is below the AI cutoff (62%). "
        "No C2PA Content Credentials were found in this image."
    )


def test_image_above_the_cutoff_is_a_warning(make_client):
    """A large image scored at or above the cutoff gets a classifier warning."""
    with make_client(image_classifier=FakeImageClassifier(estimate=0.9)) as client:
        body = request_body(image_item(image_bytes(size=LARGE)))
        result = client.post("/analyze", json=body).json()["results"][0]
    assert result["overall_state"] == "warning"
    assert result["warning_evidence"] == ["classifier"]
    assert result["classifier"]["label"] == "ai"
    assert result["explanation"].startswith("The model estimate (90%) is at or above")


def test_small_image_is_not_scored_by_the_model(make_client):
    """An image under 288 px is not given to the model, but C2PA still runs on it."""
    image_model = FakeImageClassifier()
    with make_client(image_classifier=image_model) as client:
        body = request_body(image_item(image_bytes(size=(400, 287))))
        result = client.post("/analyze", json=body).json()["results"][0]
    assert image_model.scored == []
    assert result["classifier"]["status"] == "unsupported"
    assert result["classifier"]["reason"] == "size"
    # C2PA ran but found no credentials, which says nothing, so no check completed.
    assert result["overall_state"] == "unable_to_analyze"
    assert result["explanation"].startswith(
        "Not scored by the image model: the image is smaller than 288 pixels"
    )


def test_images_are_scored_in_one_batch(make_client):
    """All large images in a request go to the model in one call."""
    image_model = FakeImageClassifier()
    with make_client(image_classifier=image_model) as client:
        body = request_body(
            image_item(image_bytes(size=LARGE)),
            image_item(image_bytes(size=(64, 64))),
            image_item(image_bytes("PNG", size=LARGE), "image/png"),
        )
        results = client.post("/analyze", json=body).json()["results"]
    assert image_model.scored == [2]
    assert [r["classifier"]["status"] for r in results] == ["completed", "unsupported", "completed"]


def test_missing_image_model_gives_an_error_finding(make_client):
    """Without an image model, images get an error finding but the request still succeeds."""
    with make_client(image_classifier=None) as client:
        response = client.post("/analyze", json=request_body(image_item(image_bytes(size=LARGE))))
    assert response.status_code == 200
    result = response.json()["results"][0]
    assert result["classifier"]["status"] == "error"
    assert result["overall_state"] == "unable_to_analyze"
    assert result["explanation"].startswith("Not scored: the image model is not available")


def test_image_model_failure_gives_error_findings(make_client):
    """If the image model raises, every scored image gets an error finding instead of a 500."""
    with make_client(image_classifier=FakeImageClassifier(fail=True)) as client:
        response = client.post("/analyze", json=request_body(image_item(image_bytes(size=LARGE))))
    assert response.status_code == 200
    assert response.json()["results"][0]["classifier"]["status"] == "error"


def test_bad_image_gets_an_item_level_result(client):
    """An invalid image gets its own unable_to_analyze result instead of failing the request."""
    body = request_body(image_item(image_bytes()), image_item(image_bytes("GIF"), "image/png"))
    results = client.post("/analyze", json=body).json()["results"]
    assert results[1]["overall_state"] == "unable_to_analyze"
    assert results[1]["explanation"] == "Unsupported image: Unsupported image format."


def test_requests_over_the_rate_limit_get_429(client):
    """SRS 5.3.3.73: 60 requests per minute per IP."""
    body = request_body({"type": "text", "text": ENGLISH})
    statuses = [client.post("/analyze", json=body).status_code for _ in range(60)]
    assert statuses == [200] * 60
    last = client.post("/analyze", json=body)
    assert last.status_code == 429
    assert int(last.headers["Retry-After"]) >= 1


def test_extension_origin_passes_cors(client):
    """The CORS preflight allows a chrome-extension:// origin."""
    response = client.options(
        "/analyze",
        headers={
            "Origin": "chrome-extension://abcdefghijklmnopabcdefghijklmnop",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.status_code == 200
