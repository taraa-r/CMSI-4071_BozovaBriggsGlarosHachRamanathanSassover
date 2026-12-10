"""Shared test setup: a test client whose text and image models are small stand-ins.

The real models are downloaded from Hugging Face, so these tests replace them with
FakeClassifier and FakeImageClassifier and never download anything. The English check (lingua),
image validation, image preparation and C2PA are the real ones.
"""

import base64
import io
import uuid
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import main, rate_limit


class FakeClassifier:
    """Stands in for TextClassifier: every text gets the same estimate."""

    version = "fake-model"
    cutoff = 0.8

    def __init__(self, estimate=0.9):
        self.estimate = estimate

    def predict(self, texts):
        """Return the same estimate for every text, as TextClassifier.predict would."""
        return [
            SimpleNamespace(
                estimate=self.estimate,
                label="ai" if self.estimate >= self.cutoff else "human",
                analyzed_chars=len(text),
                total_chars=len(text),
            )
            for text in texts
        ]


class FakeImageClassifier:
    """Stands in for ImageClassifier: every image gets the same estimate."""

    version = "fake-image-model"
    cutoff = 0.6205

    def __init__(self, estimate=0.3, fail=False):
        self.estimate = estimate
        self.fail = fail
        self.scored = []  # how many images each predict() call received

    def predict(self, images):
        """Return the same estimate for every image, as ImageClassifier.predict would."""
        if self.fail:
            raise RuntimeError("image model failed")
        self.scored.append(len(images))
        label = "ai" if self.estimate >= self.cutoff else "human"
        return [SimpleNamespace(estimate=self.estimate, label=label) for _ in images]


ENGLISH = (
    "The history of the town begins with a small group of settlers who arrived by river. "
    "They built houses along the bank and planted crops in the fields nearby. Over the years the "
    "town grew, and a school and a market were added to serve the families who lived there."
)
SPANISH = "La historia del pueblo comienza con un grupo de familias que llegaron por el rio. " * 4

# The stand-in models a test client gets unless a test asks for others.
DEFAULT_CLASSIFIER = FakeClassifier()
DEFAULT_IMAGE_CLASSIFIER = FakeImageClassifier()


@pytest.fixture(autouse=True)
def reset_rate_limit():
    """Each test starts with an empty rate-limit history."""
    rate_limit._requests.clear()
    yield
    rate_limit._requests.clear()


@pytest.fixture
def make_client(monkeypatch):
    """Return a function that builds a test client with the given stand-in models (or None)."""

    def build(classifier=DEFAULT_CLASSIFIER, image_classifier=DEFAULT_IMAGE_CLASSIFIER):
        """Build a test client whose server loads the given models instead of real ones.

        Side effect: patches model loading in app.main for the rest of the test, so models are
        never downloaded.

        Args:
            classifier: The stand-in text model, or None for "not loaded".
            image_classifier: The stand-in image model, or None for "not loaded".

        Returns:
            A TestClient for the app; use it in a with block so the models load.
        """
        monkeypatch.setattr(main, "resolve_model_dir", lambda local_dir, *_: local_dir)
        monkeypatch.setattr(main.TextClassifier, "try_load", staticmethod(lambda _dir: classifier))
        monkeypatch.setattr(
            main.ImageClassifier, "try_load", staticmethod(lambda _dir: image_classifier)
        )
        return TestClient(main.app)

    return build


@pytest.fixture
def client(make_client):
    """A test client with the default stand-in text and image models."""
    with make_client() as test_client:
        yield test_client


def image_bytes(fmt="JPEG", size=(64, 64)):
    """A small solid-color image in the given format."""
    buffer = io.BytesIO()
    Image.new("RGB", size, (120, 30, 200)).save(buffer, fmt)
    return buffer.getvalue()


def image_item(data, mime_type="image/jpeg"):
    """An image item for request_body, holding the given image bytes."""
    return {
        "type": "image",
        "image_base64": base64.b64encode(data).decode(),
        "mime_type": mime_type,
    }


def request_body(*items):
    """A valid POST /analyze body holding the given items."""
    return {
        "scan_id": str(uuid.uuid4()),
        "page_url": "https://example.com/article",
        "scan_time": "2026-12-01T10:00:00Z",
        "items": [{"item_id": str(uuid.uuid4()), **item} for item in items],
    }
