"""Adaptateurs Azure : Blob Storage, Cosmos DB (ou Table Storage) et API d'inférence.

Authentification par identité managée (DefaultAzureCredential) : aucune clé, aucune chaîne de
connexion. Paramètres d'application fournis par infra/01-provision.sh (voir infra/README.md).
Les clients sont créés une seule fois par processus et réutilisés entre les exécutions.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache

import httpx
from azure.core import MatchConditions
from azure.core.exceptions import ResourceModifiedError, ResourceNotFoundError
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient, ContentSettings

from .core import BlobChanged, BlobMissing, PermanentError, TransientError
from .models import InferenceRecord, clean_etag, public_view

log = logging.getLogger("smartdoc.azure")


@lru_cache(maxsize=1)
def credential() -> DefaultAzureCredential:
    return DefaultAzureCredential()


# ---------------------------------------------------------------- Blob Storage


class AzureBlobStore:
    def __init__(self, account_url: str | None = None):
        account_url = account_url or os.environ.get("STORAGE__blobServiceUri") \
            or f"https://{os.environ['STORAGE_ACCOUNT_NAME']}.blob.core.windows.net"
        self.service = BlobServiceClient(account_url, credential=credential())

    def download(self, container: str, name: str, etag: str) -> bytes:
        blob = self.service.get_blob_client(container, name)
        try:
            # Condition If-Match : on lit exactement la version annoncée par le message.
            return blob.download_blob(etag=_quoted(etag), match_condition=MatchConditions.IfNotModified).readall()
        except ResourceModifiedError:
            log.warning("blob %s/%s modifié depuis l'ETag %s : recherche de la version d'origine",
                        container, name, etag)
        except ResourceNotFoundError:
            log.warning("blob %s/%s introuvable : recherche dans les versions", container, name)

        # Versionnage activé sur le compte (01-provision.sh) : la version d'origine garde son ETag.
        version_id = self._find_version(container, name, etag)
        if version_id is None:
            raise BlobChanged(f"{container}/{name} : version {etag} introuvable")
        try:
            return blob.download_blob(version_id=version_id).readall()
        except ResourceNotFoundError as exc:
            raise BlobMissing(f"{container}/{name}") from exc

    def _find_version(self, container: str, name: str, etag: str) -> str | None:
        client = self.service.get_container_client(container)
        try:
            for item in client.list_blobs(name_starts_with=name, include=["versions"]):
                if item.name == name and clean_etag(item.etag or "") == clean_etag(etag):
                    return item.version_id
        except ResourceNotFoundError:
            return None
        return None

    def upload(self, container: str, name: str, data: bytes, content_type: str) -> None:
        self.service.get_blob_client(container, name).upload_blob(
            data, overwrite=True, content_settings=ContentSettings(content_type=content_type))


def _quoted(etag: str) -> str:
    return f'"{clean_etag(etag)}"'


# ---------------------------------------------------------------- Cosmos DB


class CosmosRecordStore:
    def __init__(self):
        from azure.cosmos import CosmosClient

        client = CosmosClient(os.environ["COSMOS_ENDPOINT"], credential=credential())
        database = client.get_database_client(os.environ.get("COSMOS_DATABASE", "pipeline"))
        self.container = database.get_container_client(os.environ.get("COSMOS_CONTAINER", "inferences"))

    def get(self, doc_id: str, file_name: str) -> dict | None:
        from azure.cosmos.exceptions import CosmosResourceNotFoundError

        try:
            return self.container.read_item(item=doc_id, partition_key=file_name)
        except CosmosResourceNotFoundError:
            return None

    def upsert(self, record: InferenceRecord) -> None:
        self.container.upsert_item(record.to_dict())

    def recent(self, limit: int) -> list[dict]:
        query = "SELECT TOP @n * FROM c ORDER BY c.processedAt DESC"
        items = self.container.query_items(query, parameters=[{"name": "@n", "value": limit}],
                                           enable_cross_partition_query=True)
        return [public_view(i) for i in items]


# ---------------------------------------------------------------- Table Storage (repli USE_COSMOS=false)


class TableRecordStore:
    PARTITION = "inferences"

    def __init__(self):
        from azure.data.tables import TableServiceClient

        url = os.environ.get("STORAGE__tableServiceUri") \
            or f"https://{os.environ['STORAGE_ACCOUNT_NAME']}.table.core.windows.net"
        self.table = TableServiceClient(url, credential=credential()).get_table_client("inferences")

    def get(self, doc_id: str, file_name: str) -> dict | None:
        try:
            return dict(self.table.get_entity(self.PARTITION, doc_id))
        except ResourceNotFoundError:
            return None

    def upsert(self, record: InferenceRecord) -> None:
        from azure.data.tables import UpdateMode

        entity = {"PartitionKey": self.PARTITION, "RowKey": record.id, **record.to_dict()}
        self.table.upsert_entity(entity, mode=UpdateMode.REPLACE)

    def recent(self, limit: int) -> list[dict]:
        # Volume faible (démonstration) : tri côté fonction.
        items = [dict(e) for e in self.table.list_entities()]
        items.sort(key=lambda e: e.get("processedAt", ""), reverse=True)
        return [public_view(i) for i in items[:limit]]


def record_store():
    return CosmosRecordStore() if os.environ.get("COSMOS_ENDPOINT") else TableRecordStore()


# ---------------------------------------------------------------- API d'inférence


class HttpInferenceApi:
    """Client HTTP partagé ; timeout de lecture large pour absorber le démarrage à froid (0 réplica)."""

    def __init__(self, base_url: str | None = None, timeout: httpx.Timeout | None = None):
        self.client = httpx.Client(
            base_url=(base_url or os.environ["API_URL"]).rstrip("/"),
            timeout=timeout or httpx.Timeout(connect=15.0, read=90.0, write=30.0, pool=10.0),
            headers={"User-Agent": "smartdoc-worker"},
        )

    def predict(self, request_id: str, image_base64: str) -> dict:
        try:
            response = self.client.post("/predict", json={
                "request_id": request_id, "model": "ae", "image_base64": image_base64})
        except httpx.HTTPError as exc:
            raise TransientError(f"API injoignable : {exc.__class__.__name__}: {exc}") from exc

        if response.status_code in (408, 429) or response.status_code >= 500:
            raise TransientError(f"API HTTP {response.status_code}")
        if response.status_code >= 400:
            # Requête refusée (422 : image invalide...) : la rejouer donnerait le même résultat.
            raise PermanentError(f"API HTTP {response.status_code} : {response.text[:300]}")
        try:
            return response.json()
        except ValueError as exc:
            raise TransientError("réponse de l'API non JSON") from exc


__all__ = ["AzureBlobStore", "CosmosRecordStore", "TableRecordStore", "HttpInferenceApi", "record_store"]
