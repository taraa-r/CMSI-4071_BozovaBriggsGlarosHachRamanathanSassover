"""Shared test setup: a test client whose text model is a small stand-in.

The real model is ~330 MB and not in git, so these tests replace it with FakeClassifier.
The English check (lingua) and the image checks are the real ones.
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


ENGLISH = (
    "The history of the town begins with a small group of settlers who arrived by river. "
    "They built houses along the bank and planted crops in the fields nearby. Over the years the "
    "town grew, and a school and a market were added to serve the families who lived there."
)
SPANISH = "La historia del pueblo comienza con un grupo de familias que llegaron por el rio. " * 4

# The stand-in model a test client gets unless a test asks for another one.
DEFAULT_CLASSIFIER = FakeClassifier()


@pytest.fixture(autouse=True)
def reset_rate_limit():
    """Each test starts with an empty rate-limit history."""
    rate_limit._requests.clear()
    yield
    rate_limit._requests.clear()


@pytest.fixture
def make_client(monkeypatch):
    """Return a function that builds a test client with the given stand-in model (or None)."""

    def build(classifier=DEFAULT_CLASSIFIER):
        monkeypatch.setattr(main.TextClassifier, "try_load", staticmethod(lambda _dir: classifier))
        return TestClient(main.app)

    return build


@pytest.fixture
def client(make_client):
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
