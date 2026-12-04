"""Orchestration du dispatcher et du worker, indépendante d'Azure.

Les dépendances (stockage, base, API) sont injectées : en production les adaptateurs de
``pipeline.azure``, dans les tests des doublures en mémoire.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import time
from dataclasses import dataclass
from typing import Protocol

from . import models
from .models import InferenceRecord, QueueMessage
from .validation import check_metadata, validate

log = logging.getLogger("smartdoc.pipeline")

MAX_DEQUEUE_COUNT = 5  # doit rester égal à extensions.queues.maxDequeueCount dans host.json


# ---------------------------------------------------------------- erreurs


class PermanentError(Exception):
    """Une reprise ne changerait rien : on enregistre l'échec et on acquitte le message."""


class TransientError(Exception):
    """Échec potentiellement passager : on laisse la file redélivrer le message."""


class BlobChanged(Exception):
    """Le blob n'a plus l'ETag attendu et la version d'origine est introuvable."""


class BlobMissing(Exception):
    """Le blob n'existe plus."""


# ---------------------------------------------------------------- ports


class BlobStore(Protocol):
    def download(self, container: str, name: str, etag: str) -> bytes:
        """Contenu de la version ``etag`` du blob. Lève BlobChanged ou BlobMissing."""

    def upload(self, container: str, name: str, data: bytes, content_type: str) -> None:
        """Écrit (ou écrase) un blob."""


class RecordStore(Protocol):
    def get(self, doc_id: str, file_name: str) -> dict | None: ...

    def upsert(self, record: InferenceRecord) -> None: ...

    def recent(self, limit: int) -> list[dict]: ...


class InferenceApi(Protocol):
    def predict(self, request_id: str, image_base64: str) -> dict:
        """Appelle POST /predict. Lève PermanentError (4xx) ou TransientError (réseau, 5xx)."""


# ---------------------------------------------------------------- dispatcher


def dispatch(subject: str, data: dict, event_time: str | None, blobs: BlobStore,
             records: RecordStore) -> QueueMessage | None:
    """Traite un événement BlobCreated. Renvoie le message à publier, ou None (rejet / ignoré)."""
    name = models.blob_name_from_subject(subject)
    etag = models.clean_etag(str(data.get("eTag", "")))
    size = data.get("contentLength")
    size = int(size) if size is not None else None
    uploaded_at = event_time or models.utc_now()
    if not etag:
        raise PermanentError(f"événement sans ETag pour {name}")

    early = check_metadata(name, size)
    if early is not None and (size is None or size > 50 * 1024 * 1024):
        # trop gros pour être recopié : on écrit seulement le motif
        _reject(name, etag, size, uploaded_at, early.reason, None, blobs, records)
        return None

    try:
        content = blobs.download(models.INPUT_CONTAINER, name, etag)
    except BlobChanged:
        # Une version plus récente a été déposée entre-temps : elle déclenche son propre événement.
        log.warning("dispatcher: %s a changé depuis l'événement (ETag %s), événement ignoré", name, etag)
        return None
    except BlobMissing:
        log.warning("dispatcher: %s supprimé avant validation, événement ignoré", name)
        return None

    result = early or validate(name, content)
    if not result.ok:
        _reject(name, etag, len(content), uploaded_at, result.reason, content, blobs, records,
                width=result.width, height=result.height)
        return None

    log.info("dispatcher: %s valide (%s, %sx%s, %d octets)", name, result.format, result.width,
             result.height, len(content))
    return QueueMessage(blob_name=name, etag=etag, size_bytes=len(content), timestamp=uploaded_at)


def _reject(name: str, etag: str, size: int | None, uploaded_at: str, reason: str,
            content: bytes | None, blobs: BlobStore, records: RecordStore, **dims) -> None:
    log.warning("dispatcher: %s rejeté : %s", name, reason)
    if content is not None:
        blobs.upload(models.REJECTED_CONTAINER, name, content, "application/octet-stream")
    motif = {"blob_name": name, "etag": etag, "size_bytes": size, "reason": reason,
             "uploaded_at": uploaded_at, "rejected_at": models.utc_now()}
    blobs.upload(models.REJECTED_CONTAINER, f"{name}.reason.json",
                 json.dumps(motif, ensure_ascii=False, indent=2).encode(), "application/json")
    records.upsert(InferenceRecord(
        id=models.document_id(name, etag), fileName=name, etag=etag, status=models.STATUS_REJECTED,
        uploadedAt=uploaded_at, reason=reason, inputBytes=size,
        rejectedPath=f"{models.REJECTED_CONTAINER}/{name}.reason.json", **dims))


# ---------------------------------------------------------------- worker


@dataclass
class WorkerOutcome:
    record: InferenceRecord
    duplicate: bool = False


def process_message(msg: QueueMessage, dequeue_count: int, blobs: BlobStore, records: RecordStore,
                    api: InferenceApi) -> WorkerOutcome:
    """Traite un message. Ne retourne qu'une fois TOUT persisté (le message est alors acquitté).

    - doublon (même nom + même ETag déjà traité) : rien n'est refait ;
    - erreur permanente : statut ``error`` enregistré, message acquitté ;
    - erreur passagère : exception propagée (reprise), statut ``error`` enregistré à la dernière
      tentative juste avant le passage en poison queue.
    """
    start = time.perf_counter()
    doc_id = models.document_id(msg.blob_name, msg.etag)

    existing = records.get(doc_id, msg.blob_name)
    if existing and existing.get("status") == models.STATUS_DONE:
        log.info("worker: doublon ignoré %s (ETag %s, id %s)", msg.blob_name, msg.etag, doc_id)
        return WorkerOutcome(InferenceRecord.from_dict(existing), duplicate=True)

    try:
        record = _process(msg, doc_id, dequeue_count, blobs, api, start)
    except PermanentError as exc:
        log.error("worker: échec définitif %s : %s", msg.blob_name, exc)
        record = _error_record(msg, doc_id, dequeue_count, str(exc), start)
        records.upsert(record)
        return WorkerOutcome(record)
    except Exception as exc:
        if dequeue_count >= MAX_DEQUEUE_COUNT:
            log.error("worker: dernière tentative (%d) échouée pour %s, passage en poison queue : %s",
                      dequeue_count, msg.blob_name, exc)
            records.upsert(_error_record(msg, doc_id, dequeue_count,
                                         f"poison queue après {dequeue_count} tentatives : {exc}", start))
        else:
            log.warning("worker: tentative %d/%d échouée pour %s : %s", dequeue_count,
                        MAX_DEQUEUE_COUNT, msg.blob_name, exc)
        raise

    records.upsert(record)  # en dernier : le statut done implique des fichiers déjà écrits
    return WorkerOutcome(record)


def _process(msg: QueueMessage, doc_id: str, attempts: int, blobs: BlobStore, api: InferenceApi,
             start: float) -> InferenceRecord:
    try:
        content = blobs.download(models.INPUT_CONTAINER, msg.blob_name, msg.etag)
    except BlobChanged as exc:
        raise PermanentError(f"le fichier a changé et la version {msg.etag} est introuvable") from exc
    except BlobMissing as exc:
        raise PermanentError("le fichier d'entrée n'existe plus") from exc

    rid = models.request_id(msg.blob_name, msg.etag)
    t0 = time.perf_counter()
    response = api.predict(rid, base64.b64encode(content).decode())
    api_call_ms = (time.perf_counter() - t0) * 1000

    if response.get("request_id") != rid:
        raise TransientError(f"request_id inattendu dans la réponse : {response.get('request_id')!r}")
    try:
        restored = base64.b64decode(response["restored_image_base64"], validate=True)
    except (KeyError, binascii.Error, ValueError) as exc:
        raise TransientError("réponse de l'API sans image restaurée valide") from exc

    prefix = models.output_prefix(msg.blob_name, msg.etag)
    image_path = f"{prefix}/restored.png"
    result_path = f"{prefix}/result.json"
    blobs.upload(models.OUTPUT_CONTAINER, image_path, restored, "image/png")

    processed_at = models.utc_now()
    record = InferenceRecord(
        id=doc_id, fileName=msg.blob_name, etag=msg.etag, status=models.STATUS_DONE,
        uploadedAt=msg.timestamp, processedAt=processed_at, requestId=rid,
        model=response.get("model"), modelVersion=response.get("model_version"),
        inputBytes=len(content), outputBytes=len(restored),
        inferenceMs=_num(response.get("inference_ms")), apiProcessingMs=_num(response.get("processing_ms")),
        apiCallMs=round(api_call_ms, 1), attempts=attempts,
        outputImage=f"{models.OUTPUT_CONTAINER}/{image_path}",
        outputResult=f"{models.OUTPUT_CONTAINER}/{result_path}",
    )
    record.endToEndMs = _elapsed_ms(msg.timestamp, processed_at)
    record.workerMs = round((time.perf_counter() - start) * 1000, 1)

    result = {"input": f"{models.INPUT_CONTAINER}/{msg.blob_name}", **record.to_dict()}
    blobs.upload(models.OUTPUT_CONTAINER, result_path,
                 json.dumps(result, ensure_ascii=False, indent=2).encode(), "application/json")
    return record


def _error_record(msg: QueueMessage, doc_id: str, attempts: int, reason: str, start: float) -> InferenceRecord:
    return InferenceRecord(
        id=doc_id, fileName=msg.blob_name, etag=msg.etag, status=models.STATUS_ERROR,
        uploadedAt=msg.timestamp, requestId=models.request_id(msg.blob_name, msg.etag), reason=reason[:500],
        inputBytes=msg.size_bytes, attempts=attempts, workerMs=round((time.perf_counter() - start) * 1000, 1))


def _num(value) -> float | None:
    return round(float(value), 2) if isinstance(value, (int, float)) else None


def _elapsed_ms(since: str, until: str) -> float | None:
    try:
        return round((models.parse_time(until) - models.parse_time(since)).total_seconds() * 1000, 1)
    except ValueError:
        return None
