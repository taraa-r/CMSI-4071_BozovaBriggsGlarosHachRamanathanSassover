"""End-to-end tests for GET /health and POST /analyze."""

from conftest import ENGLISH, SPANISH, FakeClassifier, image_bytes, image_item, request_body


def test_health_reports_the_loaded_model(client):
    body = client.get("/health").json()
    assert body == {
        "status": "ok",
        "model_loaded": True,
        "model_version": "fake-model",
        "rule_version": "rule-1.0",
    }


def test_health_without_a_model(make_client):
    with make_client(None) as client:
        body = client.get("/health").json()
    assert body["model_loaded"] is False
    assert body["model_version"] is None


def test_english_text_above_the_cutoff_is_a_warning(client):
    response = client.post("/analyze", json=request_body({"type": "text", "text": ENGLISH}))
    assert response.status_code == 200
    result = response.json()["results"][0]
    assert result["overall_state"] == "warning"
    assert result["warning_evidence"] == ["classifier"]
    assert result["classifier"]["status"] == "completed"
    assert result["c2pa"]["status"] == "not_applicable"
    assert result["explanation"] == "The model estimate (90%) is at or above the AI cutoff (80%)."


def test_english_text_below_the_cutoff_is_inconclusive(make_client):
    with make_client(FakeClassifier(estimate=0.3)) as client:
        response = client.post("/analyze", json=request_body({"type": "text", "text": ENGLISH}))
    result = response.json()["results"][0]
    assert result["overall_state"] == "inconclusive"
    assert result["warning_evidence"] == []


def test_short_and_non_english_text_are_unsupported_in_a_mixed_batch(client):
    body = request_body(
        {"type": "text", "text": ENGLISH},
        {"type": "text", "text": "Too short."},
        {"type": "text", "text": SPANISH},
    )
    results = client.post("/analyze", json=body).json()["results"]
    assert [r["classifier"]["status"] for r in results] == [
        "completed",
        "unsupported",
        "unsupported",
    ]
    assert [r["classifier"]["reason"] for r in results] == [None, "length", "language"]
    assert results[1]["overall_state"] == "unable_to_analyze"


def test_request_with_nothing_analyzable_is_rejected(client):
    """SRS 5.3.3.19: error when no item in the request could be analyzed."""
    response = client.post("/analyze", json=request_body({"type": "text", "text": SPANISH}))
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "no_analyzable_items"


def test_missing_model_makes_text_unanalyzable(make_client):
    with make_client(None) as client:
        response = client.post("/analyze", json=request_body({"type": "text", "text": ENGLISH}))
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "no_analyzable_items"


def test_empty_request_is_rejected(client):
    response = client.post("/analyze", json=request_body())
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "no_items"


def test_more_than_ten_items_is_rejected(client):
    body = request_body(*[{"type": "text", "text": ENGLISH}] * 11)
    response = client.post("/analyze", json=body)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"


def test_items_must_carry_their_content(client):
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
    response = client.post("/analyze", json=request_body(image_item(image_bytes())))
    assert response.status_code == 200
    result = response.json()["results"][0]
    assert result["overall_state"] == "inconclusive"
    assert result["classifier"]["reason"] == "not_available"
    assert result["c2pa"]["status"] == "missing_credential"
    assert result["synthid"]["status"] == "unavailable"


def test_bad_image_gets_an_item_level_result(client):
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
    response = client.options(
        "/analyze",
        headers={
            "Origin": "chrome-extension://abcdefghijklmnopabcdefghijklmnop",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.status_code == 200
