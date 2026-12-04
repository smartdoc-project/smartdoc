from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

INPUT_CONTAINER = "input"
OUTPUT_CONTAINER = "output"
REJECTED_CONTAINER = "rejected"

STATUS_DONE = "done"
STATUS_REJECTED = "rejected"
STATUS_ERROR = "error"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def clean_etag(etag: str) -> str:
    return etag.strip().strip('"')


def blob_name_from_subject(subject: str) -> str:
    marker = "/blobs/"
    idx = subject.find(marker)
    if idx < 0:
        raise ValueError(f"sujet Event Grid inattendu : {subject!r}")
    return subject[idx + len(marker):]


def document_id(blob_name: str, etag: str) -> str:
    digest = hashlib.sha256(f"{blob_name}|{clean_etag(etag)}".encode()).hexdigest()
    return digest[:32]


def request_id(blob_name: str, etag: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", blob_name)[:120]
    return f"{stem}-{document_id(blob_name, etag)[:12]}"


def output_prefix(blob_name: str, etag: str) -> str:
    return f"{blob_name}/{clean_etag(etag)}"


@dataclass(frozen=True)
class QueueMessage:

    blob_name: str
    etag: str
    size_bytes: int
    timestamp: str

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, raw: str | bytes) -> "QueueMessage":
        data = json.loads(raw)
        missing = {"blob_name", "etag", "size_bytes", "timestamp"} - data.keys()
        if missing:
            raise ValueError(f"message de file incomplet, champs manquants : {sorted(missing)}")
        return cls(
            blob_name=str(data["blob_name"]),
            etag=clean_etag(str(data["etag"])),
            size_bytes=int(data["size_bytes"]),
            timestamp=str(data["timestamp"]),
        )


@dataclass
class InferenceRecord:

    id: str
    fileName: str
    etag: str
    status: str
    uploadedAt: str
    processedAt: str = field(default_factory=utc_now)
    requestId: str | None = None
    reason: str | None = None
    model: str | None = None
    modelVersion: str | None = None
    inputBytes: int | None = None
    outputBytes: int | None = None
    width: int | None = None
    height: int | None = None
    inferenceMs: float | None = None
    apiProcessingMs: float | None = None
    apiCallMs: float | None = None
    workerMs: float | None = None
    endToEndMs: float | None = None
    attempts: int | None = None
    outputImage: str | None = None
    outputResult: str | None = None
    rejectedPath: str | None = None

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}

    @classmethod
    def from_dict(cls, data: dict) -> "InferenceRecord":
        known = cls.__dataclass_fields__.keys()
        return cls(**{k: v for k, v in data.items() if k in known})


PUBLIC_FIELDS = tuple(InferenceRecord.__dataclass_fields__.keys())


def public_view(item: dict) -> dict:
    return {k: item[k] for k in PUBLIC_FIELDS if item.get(k) is not None}
