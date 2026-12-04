"""End-to-end tests for GET /health and POST /analyze."""

from conftest import ENGLISH, SPANISH, FakeClassifier, image_bytes, image_item, request_body


def test_health_reports_the_loaded_model(client):
    """GET /health names the loaded model and the rule version."""
    body = client.get("/health").json()
    assert body == {
        "status": "ok",
        "model_loaded": True,
        "model_version": "fake-model",
        "rule_version": "rule-1.0",
    }


def test_health_without_a_model(make_client):
    """GET /health still answers when no model is loaded."""
    with make_client(None) as client:
        body = client.get("/health").json()
    assert body["model_loaded"] is False
    assert body["model_version"] is None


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
    """Without a model, a text-only request has nothing analyzable (400)."""
    with make_client(None) as client:
        response = client.post("/analyze", json=request_body({"type": "text", "text": ENGLISH}))
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "no_analyzable_items"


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


def test_valid_image_without_credentials(client):
    """A valid image with no C2PA credentials is inconclusive."""
    response = client.post("/analyze", json=request_body(image_item(image_bytes())))
    assert response.status_code == 200
    result = response.json()["results"][0]
    assert result["overall_state"] == "inconclusive"
    assert result["classifier"]["reason"] == "not_available"
    assert result["c2pa"]["status"] == "missing_credential"
    assert result["synthid"]["status"] == "unavailable"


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
