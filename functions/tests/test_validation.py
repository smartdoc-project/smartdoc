import pytest

from conftest import png_bytes
from pipeline.validation import MAX_BYTES, check_metadata, validate


def test_png_valide():
    result = validate("facture_001.png", png_bytes((300, 200)))
    assert result.ok and (result.format, result.width, result.height) == ("PNG", 300, 200)


def test_jpeg_valide():
    assert validate("scan.JPEG", png_bytes(fmt="JPEG")).ok


@pytest.mark.parametrize("name", ["notes.txt", "archive.pdf", "sans_extension"])
def test_extension_refusee(name):
    result = validate(name, png_bytes())
    assert not result.ok and "extension" in result.reason


def test_trop_volumineux_sans_telechargement():
    result = check_metadata("gros.png", MAX_BYTES + 1)
    assert result is not None and "volumineux" in result.reason


def test_fichier_vide():
    assert not validate("vide.png", b"").ok


def test_non_decodable():
    result = validate("faux.png", b"ceci n'est pas une image")
    assert not result.ok and "décodable" in result.reason


def test_png_tronque():
    data = png_bytes((512, 512))
    assert not validate("tronque.png", data[: len(data) // 2]).ok


def test_dimensions_trop_grandes():
    result = validate("immense.png", png_bytes((2049, 10 * 2)))
    assert not result.ok and "grandes" in result.reason


def test_dimensions_trop_petites():
    assert not validate("minuscule.png", png_bytes((8, 8))).ok


def test_extension_trompeuse():
    result = validate("photo.png", png_bytes(fmt="JPEG"))
    assert not result.ok and "trompeuse" in result.reason
