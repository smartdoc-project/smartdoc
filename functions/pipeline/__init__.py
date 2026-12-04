"""Logique métier du pipeline SmartDoc (membre 3).

Ce paquet ne dépend d'aucun SDK Azure à l'import : la validation, les clés d'idempotence,
le schéma des enregistrements et l'orchestration du worker se testent avec des doublures.
Les adaptateurs Azure (Blob, Cosmos DB / Table Storage, HTTP) sont dans ``pipeline.azure``.
"""
