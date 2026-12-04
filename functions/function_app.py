"""Function App SmartDoc (membre 3) : dispatcher, worker et recent.

    input/ --BlobCreated--> Event Grid --> dispatcher --(valide)--> inference-requests --> worker
                                               |                                          |
                                               +--(invalide)--> rejected/                 +--> POST /predict
                                                                                          +--> output/ + Cosmos DB
    Dashboard --GET /api/recent--> recent --> Cosmos DB

La logique métier est dans ``pipeline/`` (testée sans Azure) ; ce fichier ne fait que le câblage.
"""

from __future__ import annotations

import json
import logging
import os
import time
from functools import lru_cache

import azure.functions as func

from pipeline import core
from pipeline.models import QueueMessage, utc_now

# ---------------------------------------------------------------- télémétrie (docs/observabilite.md)
if os.getenv("APPLICATIONINSIGHTS_CONNECTION_STRING"):  # absent en local et dans la CI
    from azure.monitor.opentelemetry import configure_azure_monitor

    configure_azure_monitor()

from opentelemetry import metrics  # noqa: E402  (après configure_azure_monitor)

meter = metrics.get_meter("smartdoc.functions")
processing_ms = meter.create_histogram(
    "smartdoc.processing_ms", unit="ms", description="Traitement complet d'un message par le worker")
documents = meter.create_counter(
    "smartdoc.documents", unit="1", description="Documents vus par le pipeline, par étape et statut")

log = logging.getLogger("smartdoc")
app = func.FunctionApp()

QUEUE = "%QUEUE_NAME%"  # inference-requests (paramètre d'application)
RECENT_LIMIT = 20


# Clients créés à la première utilisation puis réutilisés (connexions HTTP conservées).
@lru_cache(maxsize=1)
def blobs():
    from pipeline.azure import AzureBlobStore
    return AzureBlobStore()


@lru_cache(maxsize=1)
def records():
    from pipeline.azure import record_store
    return record_store()


@lru_cache(maxsize=1)
def inference_api():
    from pipeline.azure import HttpInferenceApi
    return HttpInferenceApi()


# ---------------------------------------------------------------- dispatcher


@app.function_name("dispatcher")
@app.event_grid_trigger(arg_name="event")
@app.queue_output(arg_name="out", queue_name=QUEUE, connection="STORAGE")
def dispatcher(event: func.EventGridEvent, out: func.Out[str]) -> None:
    """Valide le document déposé ; publie un message (valide) ou écrit le rejet et son motif."""
    if event.event_type != "Microsoft.Storage.BlobCreated":
        log.info("dispatcher: événement %s ignoré", event.event_type)
        return
    event_time = event.event_time.isoformat().replace("+00:00", "Z") if event.event_time else None
    message = core.dispatch(event.subject, event.get_json() or {}, event_time, blobs(), records())
    if message is None:
        documents.add(1, {"stage": "dispatcher", "status": "rejected_or_skipped"})
        return
    out.set(message.to_json())
    documents.add(1, {"stage": "dispatcher", "status": "queued"})
    log.info("dispatcher: message publié %s", message.to_json())


# ---------------------------------------------------------------- worker


@app.function_name("worker")
@app.queue_trigger(arg_name="msg", queue_name=QUEUE, connection="STORAGE")
def worker(msg: func.QueueMessage) -> None:
    """Appelle l'API puis persiste. Une exception = reprise ; après 5 échecs : poison queue."""
    start = time.perf_counter()
    try:
        message = QueueMessage.from_json(msg.get_body())
    except (ValueError, TypeError) as exc:
        # Message mal formé : le rejouer ne servira à rien ; on le laisse aller en poison queue.
        log.error("worker: message illisible (id %s) : %s", msg.id, exc)
        raise

    status = "error"
    try:
        outcome = core.process_message(message, msg.dequeue_count or 1, blobs(), records(), inference_api())
        status = "duplicate" if outcome.duplicate else outcome.record.status
        log.info("worker: %s -> %s (tentative %s)", message.blob_name, status, msg.dequeue_count)
    finally:
        elapsed = (time.perf_counter() - start) * 1000
        processing_ms.record(elapsed, {"file_name": message.blob_name,
                                       "status": "ok" if status in ("done", "duplicate") else "error"})
        documents.add(1, {"stage": "worker", "status": status})


# ---------------------------------------------------------------- recent


@app.function_name("recent")
@app.route(route="recent", methods=["GET"], auth_level=func.AuthLevel.ANONYMOUS)
def recent(req: func.HttpRequest) -> func.HttpResponse:
    """Les 20 derniers traitements (métadonnées seulement), pour le tableau de bord.

    Accès anonyme en lecture seule : le dashboard est un site statique sans secret.
    CORS limité à l'origine du dashboard (configuré sur la Function App par l'infra).
    """
    try:
        items = records().recent(RECENT_LIMIT)
    except Exception:
        log.exception("recent: lecture de la base impossible")
        return _json({"error": "base de données indisponible"}, status=503)
    return _json({"generated_at": utc_now(), "count": len(items), "items": items})


def _json(body: dict, status: int = 200) -> func.HttpResponse:
    return func.HttpResponse(json.dumps(body, ensure_ascii=False), status_code=status,
                             mimetype="application/json", headers={"Cache-Control": "no-store"})
