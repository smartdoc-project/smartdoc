"""Validation d'un document déposé dans ``input/`` (fonction dispatcher)."""

from __future__ import annotations

import io
from dataclasses import dataclass

from PIL import Image, UnidentifiedImageError

ALLOWED_EXTENSIONS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG"}
# L'API limite image_base64 à 4 000 000 caractères : 3 000 000 octets bruts au maximum.
MAX_BYTES = 3_000_000
MIN_BYTES = 1
# Aligné sur MAX_COTE de l'API (api/main.py).
MAX_SIDE = 2048
MIN_SIDE = 16
# Protection contre les « bombes de décompression » : au-delà, Pillow lève une erreur.
Image.MAX_IMAGE_PIXELS = MAX_SIDE * MAX_SIDE * 2


@dataclass(frozen=True)
class Validation:
    ok: bool
    reason: str | None = None
    format: str | None = None
    width: int | None = None
    height: int | None = None

    @classmethod
    def reject(cls, reason: str, **kwargs) -> "Validation":
        return cls(ok=False, reason=reason, **kwargs)


def extension_of(blob_name: str) -> str:
    dot = blob_name.rfind(".")
    return blob_name[dot:].lower() if dot > blob_name.rfind("/") else ""


def check_metadata(blob_name: str, size_bytes: int | None) -> Validation | None:
    """Vérifications sans télécharger le fichier. Renvoie un rejet, ou None si tout va bien."""
    ext = extension_of(blob_name)
    if ext not in ALLOWED_EXTENSIONS:
        return Validation.reject(f"extension non acceptée ({ext or 'aucune'}) : PNG ou JPEG attendu")
    if size_bytes is not None:
        if size_bytes < MIN_BYTES:
            return Validation.reject("fichier vide")
        if size_bytes > MAX_BYTES:
            return Validation.reject(f"fichier trop volumineux ({size_bytes} octets > {MAX_BYTES})")
    return None


def validate(blob_name: str, data: bytes) -> Validation:
    """Validation complète : extension, taille, format réel, dimensions et décodabilité."""
    early = check_metadata(blob_name, len(data))
    if early is not None:
        return early

    expected = ALLOWED_EXTENSIONS[extension_of(blob_name)]
    try:
        with Image.open(io.BytesIO(data)) as img:
            fmt, (width, height) = img.format, img.size
            if fmt not in ("PNG", "JPEG"):
                return Validation.reject(f"format réel non accepté ({fmt})")
            if max(width, height) > MAX_SIDE:
                return Validation.reject(
                    f"dimensions trop grandes ({width}x{height} > {MAX_SIDE} px)",
                    format=fmt, width=width, height=height)
            if min(width, height) < MIN_SIDE:
                return Validation.reject(
                    f"dimensions trop petites ({width}x{height} < {MIN_SIDE} px)",
                    format=fmt, width=width, height=height)
            img.load()  # décode réellement les pixels : détecte les fichiers tronqués
    except (UnidentifiedImageError, Image.DecompressionBombError):
        return Validation.reject("image non décodable")
    except (OSError, SyntaxError, ValueError) as exc:
        return Validation.reject(f"image corrompue ({exc.__class__.__name__})")

    if fmt != expected:
        return Validation.reject(f"extension trompeuse : contenu {fmt}, extension {extension_of(blob_name)}",
                                 format=fmt, width=width, height=height)
    return Validation(ok=True, format=fmt, width=width, height=height)
