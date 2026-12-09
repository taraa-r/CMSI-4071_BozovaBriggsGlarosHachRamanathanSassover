# RealEye API Contract

This is the agreed shape of data between the Chrome extension and the server.
Once the team signs off, the extension, server, and ML work can proceed in parallel against it.
Section numbers (e.g. 5.3.3.16) point to the SRS.

## `POST /analyze`

One request = one batch of up to **10 items** (5.3.3.69), body at most **16 MiB** (5.3.3.68).
A full-page scan with more items sends several requests with the same `scan_id`.

### Request

```json
{
  "scan_id": "b3f1c2e0-6a4d-4f7e-9c1a-2d8e5f0a7b11",
  "page_url": "https://example.com/listing/123",
  "scan_time": "2026-10-13T18:42:05Z",
  "items": [
    {
      "item_id": "4c7d2a91-0e3b-4f6a-8b5d-91e2c7f0a3d4",
      "type": "text",
      "text": "Luxury beachfront apartment, only $800/month. Pay the deposit today to secure..."
    },
    {
      "item_id": "9a1e5f37-2b8c-4d0e-a6f1-3c5b7d9e2f80",
      "type": "image",
      "image_base64": "/9j/4AAQSkZJRgABAQ...",
      "mime_type": "image/jpeg",
      "source_url": "https://example.com/img/apartment.jpg"
    }
  ]
}
```

| Field | Notes |
|---|---|
| `scan_id` | Created by the extension (UUID) when the user clicks "Start scan". |
| `item_id` | Created by the extension as a UUID (decided). Server echoes it back (5.3.3.4, 5.3.3.15). |
| `type` | `"text"` or `"image"` (5.3.3.2). |
| `text` | 200–5000 characters after whitespace normalization, English (5.5.3). |
| `image_base64` | Base64 of the **original, unmodified bytes** of the image (decided: base64 in JSON, not multipart) so C2PA can be checked (5.3.3.7). JPEG, PNG, static WebP; ≤ 10 MiB. |

### Response — `200 OK`

```json
{
  "scan_id": "b3f1c2e0-6a4d-4f7e-9c1a-2d8e5f0a7b11",
  "rule_version": "rule-1.3",
  "results": [
    {
      "item_id": "4c7d2a91-0e3b-4f6a-8b5d-91e2c7f0a3d4",
      "type": "text",
      "overall_state": "warning",
      "conflict": false,
      "warning_evidence": ["classifier"],
      "classifier": {
        "status": "completed",
        "estimate": 0.87,
        "estimate_kind": "model_estimate",
        "label": "ai",
        "threshold": 0.8118,
        "model_version": "distilroberta-base-20261030-0247",
        "reason": null,
        "analyzed_chars": 2040,
        "total_chars": 4800
      },
      "c2pa": { "status": "not_applicable" },
      "synthid": { "status": "unavailable" },
      "limitations": ["Not all AI-generated content contains detectable credentials or watermarks."],
      "explanation": "The model estimate (87%) is at or above the AI cutoff (81%). This estimate is based on the first 2,040 of 4,800 characters."
    },
    {
      "item_id": "9a1e5f37-2b8c-4d0e-a6f1-3c5b7d9e2f80",
      "type": "image",
      "overall_state": "inconclusive",
      "conflict": false,
      "warning_evidence": [],
      "classifier": {
        "status": "completed",
        "estimate": 0.22,
        "estimate_kind": "model_estimate",
        "label": "human",
        "threshold": 0.6205,
        "model_version": "clip-mlp-20261113-0104"
      },
      "c2pa": { "status": "missing_credential", "source_type": null },
      "synthid": { "status": "unavailable" },
      "limitations": ["Not all AI-generated content carries credentials or watermarks."],
      "explanation": "The model estimate (22%) is below the AI cutoff (62%). No C2PA Content Credentials were found in this image."
    }
  ]
}
```

### Allowed values

**`overall_state`** (exactly one per item, 5.3.3.55 — precedence from SRS 5.1.1):
- `warning` — any warning trigger: estimate ≥ threshold, C2PA verified AI assertion, or SynthID detected
- `inconclusive` — at least one check completed, no trigger
- `unable_to_analyze` — no check completed

A completed check is a classifier estimate, a C2PA result of `verified_ai_assertion` or `verified_no_ai_assertion`, or a SynthID result of `detected` or `not_detected`. `missing_credential` does not count: most images have no credentials, so finding none says nothing about how an image was made. An image the model can't score (too small, or the model is unavailable) with no credentials is `unable_to_analyze`.

**`classifier.status`**: `completed` · `unsupported` (text too short/long or not English, 5.3.3.70–71, or an image too small for the model — no `estimate` returned) · `error` (model not loaded or inference failed)

**`classifier.reason`** (only when `unsupported`): `length` (outside 200–5000 characters after whitespace is collapsed) · `language` (not English) · `size` (image smaller than 288 pixels on its shorter side; C2PA and SynthID still run)

**`classifier.estimate`** is the **calibrated** model estimate (Platt scaling), 0–1. **`threshold`** is the released cutoff on that same scale (0.8118 for the text model `distilroberta-base-20261030-0247`, 0.6205 for the image model `clip-mlp-20261113-0104`); `estimate >= threshold` triggers a warning. Image warnings are always the normal (yellow) level; only text has the stronger level. An image's `explanation` starts with its estimate sentence (or why the model skipped it), then the C2PA result; the popup's result card leaves out the estimate sentence because it shows the estimate as a bar.

**`classifier.analyzed_chars` / `total_chars`**: the model reads at most the first 512 tokens. `analyzed_chars` is where the last token read ends in the text; when it is less than `total_chars`, the estimate covers only that first part, and `explanation` says so.

**`explanation`**: a plain-language sentence or two explaining the overall state (5.3.3.56), safe to show to users as-is.

**`c2pa.status`**: `verified_ai_assertion` (valid credentials from a trusted signer say generative AI made all or part of the image, including an image edited from an AI one; triggers a warning) · `verified_no_ai_assertion` (valid, trusted credentials that don't say AI) · `missing_credential` · `invalid_credential` (tampered or otherwise failed validation) · `not_applicable` (text) · `unavailable` (signer not on the trust list, or the check didn't run in time) · `error`

**`c2pa.source_type`**: for the two `verified_*` statuses, how the credentials say the image was made, as an [IPTC digital source type](https://cv.iptc.org/newscodes/digitalsourcetype/) code, such as `digitalCapture` (camera photo), `digitalCreation` (made by a person with digital tools), `trainedAlgorithmicMedia` (made by generative AI), `compositeWithTrainedAlgorithmicMedia` (edited using generative AI) or `compositeSynthetic` (includes parts made by generative AI); those last three make the status `verified_ai_assertion`. `null` otherwise, or when the credentials don't give one. `explanation` says it in plain words.

**`synthid.status`**: `detected` · `not_detected` · `not_applicable` · `unavailable` · `error`. For now always `unavailable` for images, because no SynthID detector is available to outside apps; it is not mentioned in `explanation` and the popup doesn't show it.

**`warning_evidence`**: list of which methods triggered the warning — any of `classifier`, `c2pa`, `synthid` (5.3.1.28).

**`conflict`**: `true` when there is a warning trigger *and* a below-threshold classifier estimate. It never changes `overall_state` (5.3.3.54).

### Errors

| HTTP | `code` | When | SRS |
|---|---|---|---|
| `400` | `no_items` | The request has no items | 5.3.3.3 |
| `400` | `no_analyzable_items` | No item could be analyzed (e.g. every text is too short or not English, and no image passed validation) | 5.3.3.19 |
| `400` | `invalid_request` | The `Content-Length` header is not a number | |
| `413` | `request_too_large` | Body over 16 MiB | 5.3.3.68 |
| `422` | `invalid_request` | The body doesn't match the request format, including more than 10 items | 5.3.3.69 |
| `429` | `rate_limit_exceeded` | Over 60 requests/minute from one IP; includes `Retry-After` header | 5.3.3.73 |
| `500` | `server_error` | Unexpected server error | |
| `503` | `model_unavailable` | No item could be analyzed because the request has text and the text model isn't loaded (it failed to download or load at startup). Takes precedence over `no_analyzable_items`. | 5.3.3.19 |

An image outside the format or size limits (5.3.3.72) does not fail the request: that item comes back
`unable_to_analyze` with the reason in `explanation`, and the other items are analyzed as usual.

Not implemented yet: `403` when the browser `Origin` is not the RealEye extension (5.3.3.74). For now
CORS only stops browsers on other sites from reading the response.

Error body:

```json
{ "error": { "code": "invalid_request", "message": "items: List should have at most 10 items after validation, not 11" } }
```

## `GET /health`

Returns `{"status": "ok", "model_loaded": true, "model_version": "distilroberta-base-20261030-0247", "image_model_loaded": true, "image_model_version": "clip-mlp-20261113-0104", "rule_version": "rule-1.3"}`. `model_loaded` / `model_version` describe the text model. A `*_loaded` field is `false` (and its version `null`) when that model could not be downloaded or loaded; the server still answers. Without the text model, text items can't be analyzed (a request with nothing else to analyze gets `503 model_unavailable`); without the image model, images get `classifier.status: "error"` but still get C2PA and SynthID results.

## Not in this draft yet

Share links (`POST /reports`, `GET /r/{id}`) — Stage 5, will be added later.

## Decided

- Images are sent as base64 inside the JSON (simpler; ~33% size overhead counts toward 16 MiB). Multipart can replace it later without changing other fields.
- `item_id` is a UUID generated by the extension.
- More than 10 items returns `422` (request is readable but breaks a rule).
