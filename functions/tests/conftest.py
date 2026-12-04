"""Doublures en mémoire des ports du pipeline (Blob, base, API)."""

import base64
import io

import pytest
from PIL import Image

from pipeline.core import BlobChanged, BlobMissing, TransientError
from pipeline.models import InferenceRecord, clean_etag, public_view


def png_bytes(size=(64, 64), fmt="PNG") -> bytes:
    buffer = io.BytesIO()
    Image.new("L", size, 200).save(buffer, format=fmt)
    return buffer.getvalue()


class FakeBlobs:
    def __init__(self):
        self.versions: dict[tuple[str, str], list[tuple[str, bytes]]] = {}  # (container, name) -> [(etag, data)]
        self.uploads: dict[tuple[str, str], bytes] = {}
        self.upload_count = 0

    def put(self, container, name, data, etag):
        self.versions.setdefault((container, name), []).append((etag, data))

    def download(self, container, name, etag):
        versions = self.versions.get((container, name))
        if not versions:
            raise BlobMissing(name)
        for version_etag, data in versions:
            if version_etag == clean_etag(etag):
                return data
        raise BlobChanged(name)

    def upload(self, container, name, data, content_type):
        self.upload_count += 1
        self.uploads[(container, name)] = data


class FakeRecords:
    def __init__(self):
        self.items: dict[str, dict] = {}
        self.upserts = 0

    def get(self, doc_id, file_name):
        return self.items.get(doc_id)

    def upsert(self, record: InferenceRecord):
        self.upserts += 1
        self.items[record.id] = record.to_dict()

    def recent(self, limit):
        items = sorted(self.items.values(), key=lambda i: i["processedAt"], reverse=True)
        return [public_view(i) for i in items[:limit]]


class FakeApi:
    def __init__(self, fail_with: Exception | None = None):
        self.calls = 0
        self.fail_with = fail_with

    def predict(self, request_id, image_base64):
        self.calls += 1
        if self.fail_with is not None:
            raise self.fail_with
        base64.b64decode(image_base64, validate=True)
        return {"request_id": request_id, "model": "ae", "model_version": "mock",
                "restored_image_base64": image_base64, "inference_ms": 12.5, "processing_ms": 20.1}


@pytest.fixture
def blobs():
    return FakeBlobs()


@pytest.fixture
def records():
    return FakeRecords()


@pytest.fixture
def api():
    return FakeApi()


@pytest.fixture
def down_api():
    return FakeApi(fail_with=TransientError("API injoignable"))
