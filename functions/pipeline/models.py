"""Contrats de données : message de file, clés d'idempotence, enregistrement persistant."""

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
    """Les ETag arrivent parfois entre guillemets (SDK) et parfois sans (Event Grid)."""
    return etag.strip().strip('"')


def blob_name_from_subject(subject: str) -> str:
    """``/blobServices/default/containers/input/blobs/a/b.png`` -> ``a/b.png``."""
    marker = "/blobs/"
    idx = subject.find(marker)
    if idx < 0:
        raise ValueError(f"sujet Event Grid inattendu : {subject!r}")
    return subject[idx + len(marker):]


def document_id(blob_name: str, etag: str) -> str:
    """Clé stable d'une VERSION de document : même nom + même ETag = même identifiant.

    Une redélivrance du même message produit le même id (doublon détecté) ; une nouvelle version
    du fichier (nouvel ETag) produit un id différent (ce n'est pas un doublon).
    Utilisable comme id Cosmos DB et RowKey Table Storage (pas de / \\ ? #).
    """
    digest = hashlib.sha256(f"{blob_name}|{clean_etag(etag)}".encode()).hexdigest()
    return digest[:32]


def request_id(blob_name: str, etag: str) -> str:
    """Identifiant lisible transmis à l'API (``request_id``, 200 caractères maximum)."""
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", blob_name)[:120]
    return f"{stem}-{document_id(blob_name, etag)[:12]}"


def output_prefix(blob_name: str, etag: str) -> str:
    """Chemins de sortie déterministes : une reprise écrase le même fichier, sans doublon."""
    return f"{blob_name}/{clean_etag(etag)}"


@dataclass(frozen=True)
class QueueMessage:
    """Message ``inference-requests`` (README, section 4) : métadonnées seulement, pas l'image."""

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
    """Métadonnées d'un traitement : un document Cosmos DB (clé de partition ``/fileName``).

    Volontairement plat (compatible Table Storage). Les chemins sont relatifs au compte de stockage.
    """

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


# Champs exposés au tableau de bord par /api/recent (aucun champ interne Cosmos : _rid, _etag...).
PUBLIC_FIELDS = tuple(InferenceRecord.__dataclass_fields__.keys())


def public_view(item: dict) -> dict:
    return {k: item[k] for k in PUBLIC_FIELDS if item.get(k) is not None}
