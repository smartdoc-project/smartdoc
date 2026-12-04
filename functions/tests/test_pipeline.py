"""Scénarios de fiabilité demandés au membre 3 : valide, invalide, doublon, erreur persistante."""

import json

import pytest

from conftest import FakeApi, png_bytes
from pipeline import core, models
from pipeline.core import MAX_DEQUEUE_COUNT, PermanentError, TransientError, dispatch, process_message
from pipeline.models import QueueMessage

SUBJECT = "/blobServices/default/containers/input/blobs/{}"
UPLOADED = "2026-11-24T09:00:00.000Z"


def event(name, etag="0x8ABC123", size=None, data=None):
    return SUBJECT.format(name), {"eTag": etag, "contentLength": size if size is not None else len(data or b"")}


def message(name="facture_001.png", etag="0x8ABC123", size=1000):
    return QueueMessage(blob_name=name, etag=etag, size_bytes=size, timestamp=UPLOADED)


# ---------------------------------------------------------------- contrats


def test_message_de_file_aller_retour():
    msg = message()
    assert QueueMessage.from_json(msg.to_json()) == msg
    assert set(json.loads(msg.to_json())) == {"blob_name", "etag", "size_bytes", "timestamp"}


def test_message_incomplet():
    with pytest.raises(ValueError):
        QueueMessage.from_json('{"blob_name": "a.png"}')


def test_cle_stable_et_sensible_a_la_version():
    assert models.document_id("a.png", '"0x1"') == models.document_id("a.png", "0x1")
    assert models.document_id("a.png", "0x1") != models.document_id("a.png", "0x2")
    assert "/" not in models.document_id("dossier/a.png", "0x1")
    assert len(models.request_id("x" * 500 + ".png", "0x1")) <= 200


def test_nom_depuis_le_sujet_event_grid():
    assert models.blob_name_from_subject(SUBJECT.format("dossier/a.png")) == "dossier/a.png"


# ---------------------------------------------------------------- dispatcher


def test_dispatch_valide_publie_un_message(blobs, records):
    data = png_bytes()
    blobs.put("input", "facture_001.png", data, "0x8ABC123")
    msg = dispatch(*event("facture_001.png", data=data), UPLOADED, blobs, records)
    assert msg == QueueMessage("facture_001.png", "0x8ABC123", len(data), UPLOADED)
    assert records.items == {} and blobs.upload_count == 0


def test_dispatch_invalide_ecrit_le_rejet_et_son_motif(blobs, records):
    data = b"texte brut"
    blobs.put("input", "notes.txt", data, "0x1")
    assert dispatch(*event("notes.txt", "0x1", data=data), UPLOADED, blobs, records) is None
    assert blobs.uploads[("rejected", "notes.txt")] == data
    motif = json.loads(blobs.uploads[("rejected", "notes.txt.reason.json")])
    assert "extension" in motif["reason"] and motif["etag"] == "0x1"
    (record,) = records.items.values()
    assert record["status"] == "rejected" and record["rejectedPath"] == "rejected/notes.txt.reason.json"


def test_dispatch_image_corrompue(blobs, records):
    data = b"\x89PNG\r\n\x1a\n pas vraiment"
    blobs.put("input", "casse.png", data, "0x2")
    assert dispatch(*event("casse.png", "0x2", data=data), UPLOADED, blobs, records) is None
    assert next(iter(records.items.values()))["status"] == "rejected"


def test_dispatch_ignore_un_evenement_perime(blobs, records):
    """Le fichier a été remplacé avant validation : la nouvelle version a son propre événement."""
    blobs.put("input", "a.png", png_bytes(), "0xNEW")
    assert dispatch(*event("a.png", "0xOLD", size=100), UPLOADED, blobs, records) is None
    assert records.items == {} and blobs.upload_count == 0


# ---------------------------------------------------------------- worker : cas nominal


def test_worker_traite_et_persiste(blobs, records, api):
    data = png_bytes()
    blobs.put("input", "facture_001.png", data, "0x8ABC123")
    outcome = process_message(message(size=len(data)), 1, blobs, records, api)

    assert not outcome.duplicate and api.calls == 1
    prefix = "facture_001.png/0x8ABC123"
    assert blobs.uploads[("output", f"{prefix}/restored.png")] == data
    result = json.loads(blobs.uploads[("output", f"{prefix}/result.json")])
    assert result["status"] == "done" and result["input"] == "input/facture_001.png"

    stored = records.items[models.document_id("facture_001.png", "0x8ABC123")]
    assert stored["status"] == "done" and stored["model"] == "ae" and stored["modelVersion"] == "mock"
    assert stored["outputImage"] == f"output/{prefix}/restored.png"
    assert stored["inferenceMs"] == 12.5 and stored["endToEndMs"] > 0


def test_worker_doublon_ne_retraite_pas(blobs, records, api):
    blobs.put("input", "facture_001.png", png_bytes(), "0x8ABC123")
    process_message(message(), 1, blobs, records, api)
    uploads, upserts = blobs.upload_count, records.upserts

    outcome = process_message(message(), 1, blobs, records, api)  # redélivrance du même message
    assert outcome.duplicate
    assert api.calls == 1 and blobs.upload_count == uploads and records.upserts == upserts


def test_nouvelle_version_n_est_pas_un_doublon(blobs, records, api):
    blobs.put("input", "a.png", png_bytes((64, 64)), "0x1")
    blobs.put("input", "a.png", png_bytes((128, 128)), "0x2")
    process_message(message("a.png", "0x1"), 1, blobs, records, api)
    outcome = process_message(message("a.png", "0x2"), 1, blobs, records, api)
    assert not outcome.duplicate and api.calls == 2 and len(records.items) == 2
    assert ("output", "a.png/0x1/restored.png") in blobs.uploads
    assert ("output", "a.png/0x2/restored.png") in blobs.uploads


def test_worker_lit_la_version_d_origine(blobs, records, api):
    """Le blob a été écrasé après la mise en file : on traite la version annoncée, pas la nouvelle."""
    original, nouveau = png_bytes((64, 64)), png_bytes((96, 96))
    blobs.put("input", "a.png", original, "0x1")
    blobs.put("input", "a.png", nouveau, "0x2")
    process_message(message("a.png", "0x1"), 1, blobs, records, api)
    assert blobs.uploads[("output", "a.png/0x1/restored.png")] == original


# ---------------------------------------------------------------- worker : erreurs


def test_version_introuvable_echec_definitif_sans_reprise(blobs, records, api):
    blobs.put("input", "a.png", png_bytes(), "0x2")
    outcome = process_message(message("a.png", "0x1"), 1, blobs, records, api)  # ne lève pas : acquitté
    assert outcome.record.status == "error" and "introuvable" in outcome.record.reason
    assert api.calls == 0


def test_erreur_api_permanente_acquittee(blobs, records):
    blobs.put("input", "a.png", png_bytes(), "0x1")
    api = FakeApi(fail_with=PermanentError("API HTTP 422"))
    outcome = process_message(message("a.png", "0x1"), 1, blobs, records, api)
    assert outcome.record.status == "error" and "422" in outcome.record.reason


def test_erreur_passagere_relancee_pour_reprise(blobs, records, down_api):
    blobs.put("input", "a.png", png_bytes(), "0x1")
    for attempt in range(1, MAX_DEQUEUE_COUNT):
        with pytest.raises(TransientError):
            process_message(message("a.png", "0x1"), attempt, blobs, records, down_api)
        assert records.items == {}  # rien n'est enregistré avant la dernière tentative


def test_erreur_persistante_poison_queue(blobs, records, down_api):
    blobs.put("input", "a.png", png_bytes(), "0x1")
    with pytest.raises(TransientError):  # la file transfère alors le message en poison queue
        process_message(message("a.png", "0x1"), MAX_DEQUEUE_COUNT, blobs, records, down_api)
    (record,) = records.items.values()
    assert record["status"] == "error" and "poison" in record["reason"] and record["attempts"] == 5


def test_reprise_apres_echec_passager_reussit(blobs, records, api):
    blobs.put("input", "a.png", png_bytes(), "0x1")
    flaky = FakeApi(fail_with=TransientError("timeout"))
    with pytest.raises(TransientError):
        process_message(message("a.png", "0x1"), 1, blobs, records, flaky)
    outcome = process_message(message("a.png", "0x1"), 2, blobs, records, api)
    assert outcome.record.status == "done" and outcome.record.attempts == 2


def test_reponse_api_incoherente(blobs, records):
    blobs.put("input", "a.png", png_bytes(), "0x1")

    class WrongApi(FakeApi):
        def predict(self, request_id, image_base64):
            return {**super().predict(request_id, image_base64), "request_id": "autre"}

    with pytest.raises(TransientError):
        process_message(message("a.png", "0x1"), 1, blobs, records, WrongApi())


def test_max_dequeue_aligne_sur_host_json():
    from pathlib import Path

    host = json.loads((Path(__file__).parents[1] / "host.json").read_text(encoding="utf-8"))
    assert host["extensions"]["queues"]["maxDequeueCount"] == core.MAX_DEQUEUE_COUNT


# ---------------------------------------------------------------- recent


def test_recent_tri_et_limite(records):
    for i in range(25):
        records.upsert(models.InferenceRecord(
            id=f"id{i}", fileName=f"f{i}.png", etag="0x1", status="done", uploadedAt=UPLOADED,
            processedAt=f"2026-11-24T09:00:{i:02d}.000Z"))
    items = records.recent(20)
    assert len(items) == 20 and items[0]["fileName"] == "f24.png"
