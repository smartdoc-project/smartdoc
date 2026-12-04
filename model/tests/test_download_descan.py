import io
import random
from pathlib import Path
from urllib.request import Request
from zipfile import ZipFile

import pytest

from datasets import download_descan


def test_extract_pairs_over_http_ranges(tmp_path: Path, monkeypatch):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr("Train/clean/page.tif", b"original")
        archive.writestr("Train/scan/page.tif", b"scan")
        archive.writestr("Train/scan/unpaired.tif", b"scan without an original")
        archive.writestr("unrequested.bin", bytes(1024 * 1024))
    payload = buffer.getvalue()
    transferred = 0

    def open_range(request: Request, timeout: int) -> io.BytesIO:
        nonlocal transferred
        start, end = map(
            int, request.headers["Range"].removeprefix("bytes=").split("-")
        )
        data = payload[start : end + 1]
        transferred += len(data)
        response = io.BytesIO(data)
        response.status = 206
        response.headers = {"Content-Range": f"bytes {start}-{end}/{len(payload)}"}
        return response

    monkeypatch.setattr(download_descan, "urlopen", open_range)
    with (
        io.BufferedReader(
            download_descan.RemoteArchive("https://example.test/Train.zip")
        ) as stream,
        ZipFile(stream) as archive,
    ):
        assert (
            download_descan.extract_pairs(archive, tmp_path, 1, random.Random(42)) == 1
        )
    assert (tmp_path / "clean/page.tif").read_bytes() == b"original"
    assert (tmp_path / "noisy/page.tif").read_bytes() == b"scan"
    assert transferred < len(payload)


def test_download_rejects_full_response(monkeypatch):
    response = io.BytesIO()
    response.status = 200
    response.headers = {}
    monkeypatch.setattr(download_descan, "urlopen", lambda *args, **kwargs: response)

    with pytest.raises(OSError, match="did not serve range 0-0: HTTP 200"):
        download_descan.RemoteArchive("https://example.test/Train.zip")
