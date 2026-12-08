"""Request and response shapes for POST /analyze. See docs/api-contract.md."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

MAX_ITEMS_PER_REQUEST = 10  # SRS 5.3.3.69


# ---------- Request ----------


class AnalyzeItem(BaseModel):
    """One piece of page content to analyze: a text block or an image (SRS 5.3.3.2)."""

    item_id: UUID
    type: Literal["text", "image"]
    text: str | None = None
    image_base64: str | None = None
    mime_type: Literal["image/jpeg", "image/png", "image/webp"] | None = None
    source_url: str | None = None

    @model_validator(mode="after")
    def validate_item_content(self):
        """Require text on text items, and image_base64 and mime_type on image items.

        Returns:
            The item, unchanged.

        Raises:
            ValueError: if a required field is missing or empty. FastAPI turns this into a 422.
        """
        # Each item type has its own required fields.
        match self.type:
            case "text":
                if self.text is None or not self.text.strip():
                    raise ValueError("Text items must include non-empty text.")

            case "image":
                if not self.image_base64 or not self.image_base64.strip():
                    raise ValueError("Image items must include image_base64.")

                if self.mime_type is None:
                    raise ValueError("Image items must include mime_type.")

        return self


class AnalyzeRequest(BaseModel):
    """Body of POST /analyze: one batch of up to 10 items from one scan."""

    scan_id: UUID
    page_url: str
    scan_time: datetime
    items: list[AnalyzeItem] = Field(max_length=MAX_ITEMS_PER_REQUEST)


# ---------- Response ----------

OverallState = Literal[
    "warning",
    "inconclusive",
    "unable_to_analyze",
]


class ClassifierFinding(BaseModel):
    """What the model said about an item, or why it gave no estimate ("reason")."""

    status: Literal["completed", "unsupported", "error"]
    estimate: float | None = None
    estimate_kind: Literal["model_estimate"] = "model_estimate"
    label: Literal["ai", "human"] | None = None
    threshold: float | None = None
    model_version: str | None = None

    reason: (
        Literal[
            "length",
            "language",
            "size",
        ]
        | None
    ) = None

    analyzed_chars: int | None = None
    total_chars: int | None = None


class C2PAFinding(BaseModel):
    """Result of checking an image's C2PA Content Credentials ("not_applicable" for text)."""

    status: Literal[
        "verified_ai_assertion",
        "verified_no_ai_assertion",
        "missing_credential",
        "invalid_credential",
        "not_applicable",
        "unavailable",
        "error",
    ]
    # How the credentials say the image was made: an IPTC digital source type code such as
    # "digitalCapture" (a camera photo) or "trainedAlgorithmicMedia" (generative AI). Only set for
    # verified credentials that give one.
    source_type: str | None = None


class SynthIDFinding(BaseModel):
    """Result of checking for a SynthID watermark ("unavailable" until a detector is connected)."""

    status: Literal[
        "detected",
        "not_detected",
        "not_applicable",
        "unavailable",
        "error",
    ]


class ItemResult(BaseModel):
    """Everything the extension shows for one item: the overall state and each check's finding."""

    item_id: UUID
    type: Literal["text", "image"]
    overall_state: OverallState
    conflict: bool
    warning_evidence: list[Literal["classifier", "c2pa", "synthid"]]
    classifier: ClassifierFinding
    c2pa: C2PAFinding
    synthid: SynthIDFinding
    limitations: list[str]
    explanation: str


class AnalyzeResponse(BaseModel):
    """Response to POST /analyze: one result per submitted item, in the same order."""

    scan_id: UUID
    rule_version: str
    results: list[ItemResult]
