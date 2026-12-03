from __future__ import annotations

import zipfile
import zlib
from pathlib import Path

import pytest

from voix.data.range_zip import BytesRangeReader, HttpRangeReader, RangeZip


def _build_zip(path: Path) -> dict[str, bytes]:
    payloads = {
        "audio/s1/aaaa1a.wav": b"RIFF" + bytes(range(64)),
        "audio/s1/aaaa2a.wav": b"RIFF" + b"x" * 1000,
        "audio/s19/bbbb1a.wav": b"RIFF" + b"y" * 2048,
    }
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("audio/s1/aaaa1a.wav", payloads["audio/s1/aaaa1a.wav"], compress_type=zipfile.ZIP_STORED)
        archive.writestr("audio/s1/aaaa2a.wav", payloads["audio/s1/aaaa2a.wav"], compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr("audio/s19/bbbb1a.wav", payloads["audio/s19/bbbb1a.wav"], compress_type=zipfile.ZIP_DEFLATED)
    return payloads


def test_range_zip_reads_stored_and_deflated_members(tmp_path: Path):
    archive_path = tmp_path / "sample.zip"
    payloads = _build_zip(archive_path)
    reader = BytesRangeReader(archive_path.read_bytes())

    with RangeZip(reader) as archive:
        assert sorted(archive.namelist()) == sorted(payloads)
        for name, expected in payloads.items():
            assert archive.read(name) == expected


def test_range_zip_extracts_to_disk(tmp_path: Path):
    archive_path = tmp_path / "sample.zip"
    payloads = _build_zip(archive_path)
    reader = BytesRangeReader(archive_path.read_bytes())

    with RangeZip(reader) as archive:
        destination = archive.extract("audio/s19/bbbb1a.wav", tmp_path / "out" / "b.wav")

    assert destination.read_bytes() == payloads["audio/s19/bbbb1a.wav"]


def test_bytes_reader_rejects_out_of_range():
    reader = BytesRangeReader(b"0123456789")
    assert reader.read_range(2, 5) == b"2345"
    with pytest.raises(ValueError):
        reader.read_range(5, 4)
    with pytest.raises(ValueError):
        reader.read_range(0, 10)


def test_range_zip_checks_crc(tmp_path: Path):
    archive_path = tmp_path / "sample.zip"
    _build_zip(archive_path)
    data = bytearray(archive_path.read_bytes())
    reader = BytesRangeReader(bytes(data))

    with RangeZip(reader) as archive:
        info = archive.getinfo("audio/s1/aaaa2a.wav")
        # Corrupt the first compressed byte. The deflate stream may still
        # decompress or fail; either path must not return the original payload.
        corrupt = bytearray(data)
        header = bytes(corrupt[info.header_offset : info.header_offset + 30])
        name_len = int.from_bytes(header[26:28], "little")
        extra_len = int.from_bytes(header[28:30], "little")
        offset = info.header_offset + 30 + name_len + extra_len
        corrupt[offset] ^= 0xFF
        archive._reader = BytesRangeReader(bytes(corrupt))  # noqa: SLF001 - test hook

        with pytest.raises((ValueError, zlib.error)):
            archive.read("audio/s1/aaaa2a.wav")


class _FakeRangeResponse:
    status_code = 206

    def __init__(self, payload: bytes, total: int):
        self.content = payload
        self.headers = {"Content-Range": f"bytes 0-{len(payload) - 1}/{total}"}

    def close(self) -> None:
        pass


class _FakeRangeSession:
    def __init__(self, data: bytes):
        self.data = data
        self.ranges: list[tuple[int, int]] = []

    def mount(self, *args, **kwargs) -> None:
        pass

    def get(self, url, *, headers, timeout, stream=False):
        start_text, end_text = headers["Range"].split("=", 1)[1].split("-", 1)
        start = int(start_text)
        end = int(end_text) if end_text else len(self.data) - 1
        self.ranges.append((start, end))
        return _FakeRangeResponse(self.data[start : end + 1], len(self.data))


def test_http_range_reader_spans_multiple_cached_blocks():
    data = bytes(range(256)) * 40
    session = _FakeRangeSession(data)
    reader = HttpRangeReader(
        "https://example.invalid/archive.zip", session=session, block_size=4096
    )

    assert reader.read_range(2, 10000) == data[2:10001]
    # One probe plus one request per 4 KiB block; the first block serves 2-4095.
    assert session.ranges == [(0, 0), (0, 4095), (4096, 8191), (8192, 10239)]
