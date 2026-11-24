"""Read individual ZIP members over HTTP range requests.

The GRID corpus ships one monolithic 2.6 GB audio archive and ~0.4 GB per-talker
video archives.  Downloading them whole is wasteful when only a few clips per
talker are needed.  This module exposes a small range-reader abstraction plus a
``RangeZip`` wrapper that fetches member bytes directly.

It is read-only and does not trust the central directory alone: every member is
decompressed locally and its size and CRC are checked before it is returned.

``voix.data.remote_zip`` is a separate, older module used by the VoxCeleb2
Parquet/ZIP pipeline.  Keep the two interfaces distinct: this one addresses
members by explicit byte ranges and verifies CRCs; that one wraps
``zipfile.ZipFile`` over a seekable ``RemoteFile``.
"""

from __future__ import annotations

import io
import struct
import zipfile
import zlib
from pathlib import Path
from typing import Protocol, runtime_checkable

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

LOCAL_HEADER = struct.Struct("<4sHHHHHIIIHH")
LOCAL_SIGNATURE = b"PK\x03\x04"


@runtime_checkable
class RangeReader(Protocol):
    """Random-access byte source used by :class:`RangeZip`."""

    size: int

    def read_range(self, start: int, end: int) -> bytes:
        """Return bytes ``[start, end]`` inclusive."""


class BytesRangeReader:
    """In-memory range reader for tests and local archives."""

    def __init__(self, data: bytes):
        self._data = bytes(data)
        self.size = len(self._data)

    def read_range(self, start: int, end: int) -> bytes:
        if start < 0 or end < start or end >= self.size:
            raise ValueError(f"range {start}-{end} outside 0-{self.size - 1}")
        return self._data[start : end + 1]


class HttpRangeReader:
    """HTTP range reader with retries and a small aligned block cache."""

    def __init__(
        self,
        url: str,
        *,
        session: requests.Session | None = None,
        block_size: int = 1024 * 1024,
        timeout: tuple[float, float] = (30.0, 120.0),
    ):
        self.url = str(url)
        self.block_size = max(4096, int(block_size))
        self.timeout = timeout
        self._cache_start = -1
        self._cache = b""
        self._owns_session = session is None
        self._session = session or requests.Session()
        retry = Retry(
            total=5,
            backoff_factor=0.5,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET"}),
        )
        self._session.mount("https://", HTTPAdapter(max_retries=retry))
        self._session.mount("http://", HTTPAdapter(max_retries=retry))
        self.size = self._probe_size()

    def _probe_size(self) -> int:
        response = self._session.get(
            self.url,
            headers={"Range": "bytes=0-0"},
            timeout=self.timeout,
            stream=True,
        )
        try:
            if response.status_code != 206:
                raise RuntimeError(
                    f"server did not honour a range request for {self.url}: "
                    f"HTTP {response.status_code}"
                )
            content_range = response.headers.get("Content-Range", "")
            total = content_range.rsplit("/", 1)[-1]
            if not total.isdigit():
                raise RuntimeError(f"missing total size in {content_range!r}")
            return int(total)
        finally:
            response.close()

    def read_range(self, start: int, end: int) -> bytes:
        if start < 0 or end < start or end >= self.size:
            raise ValueError(f"range {start}-{end} outside 0-{self.size - 1}")
        chunks: list[bytes] = []
        position = start
        while position <= end:
            block_start = (position // self.block_size) * self.block_size
            block_end = min(block_start + self.block_size - 1, self.size - 1)
            if not (
                self._cache_start <= position
                and position <= self._cache_start + len(self._cache) - 1
            ):
                response = self._session.get(
                    self.url,
                    headers={"Range": f"bytes={block_start}-{block_end}"},
                    timeout=self.timeout,
                )
                if response.status_code != 206:
                    raise RuntimeError(
                        f"range request failed for {self.url}: HTTP {response.status_code}"
                    )
                payload = response.content
                if len(payload) != block_end - block_start + 1:
                    raise RuntimeError(
                        f"short range response for {self.url}: {len(payload)} bytes"
                    )
                self._cache = payload
                self._cache_start = block_start
            take_end = min(end, self._cache_start + len(self._cache) - 1)
            offset = position - self._cache_start
            chunks.append(self._cache[offset : offset + (take_end - position) + 1])
            position = take_end + 1
        return b"".join(chunks)

    def close(self) -> None:
        if self._owns_session:
            self._session.close()


class HttpRangeFile(io.RawIOBase):
    """Seekable file-like adapter so :mod:`zipfile` can read the central directory."""

    def __init__(self, reader: RangeReader):
        super().__init__()
        self._reader = reader
        self._pos = 0

    def readable(self) -> bool:  # noqa: D102 - io protocol
        return True

    def seekable(self) -> bool:  # noqa: D102 - io protocol
        return True

    def tell(self) -> int:  # noqa: D102 - io protocol
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:  # noqa: D102
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self._pos + offset
        elif whence == io.SEEK_END:
            position = self._reader.size + offset
        else:
            raise ValueError(f"invalid whence {whence}")
        if position < 0:
            raise ValueError("negative seek position")
        self._pos = position
        return self._pos

    def readinto(self, buffer) -> int:  # noqa: D102 - io protocol
        if self._pos >= self._reader.size:
            return 0
        view = memoryview(buffer).cast("B")
        end = min(self._pos + len(view), self._reader.size) - 1
        payload = self._reader.read_range(self._pos, end)
        view[: len(payload)] = payload
        self._pos += len(payload)
        return len(payload)


class RangeZip:
    """Minimal read-only ZIP facade backed by a :class:`RangeReader`."""

    def __init__(self, reader: RangeReader):
        self._reader = reader
        self._file = HttpRangeFile(reader)
        self._zip = zipfile.ZipFile(self._file)

    def close(self) -> None:
        try:
            self._zip.close()
        finally:
            self._file.close()
            close = getattr(self._reader, "close", None)
            if close is not None:
                close()

    def __enter__(self) -> "RangeZip":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def infolist(self) -> list[zipfile.ZipInfo]:
        return self._zip.infolist()

    def namelist(self) -> list[str]:
        return self._zip.namelist()

    def getinfo(self, name: str) -> zipfile.ZipInfo:
        return self._zip.getinfo(name)

    def read(self, member: str | zipfile.ZipInfo) -> bytes:
        info = self._zip.getinfo(member) if isinstance(member, str) else member
        header = self._reader.read_range(info.header_offset, info.header_offset + 29)
        fields = LOCAL_HEADER.unpack(header)
        if fields[0] != LOCAL_SIGNATURE:
            raise ValueError(f"bad local header for {info.filename}")
        name_len, extra_len = fields[-2], fields[-1]
        data_start = info.header_offset + 30 + name_len + extra_len
        data_end = data_start + info.compress_size - 1
        compressed = self._reader.read_range(data_start, data_end)
        if info.compress_type == zipfile.ZIP_STORED:
            payload = compressed
        elif info.compress_type == zipfile.ZIP_DEFLATED:
            payload = zlib.decompress(compressed, -15)
        else:
            raise ValueError(
                f"unsupported compression type {info.compress_type} for {info.filename}"
            )
        if len(payload) != info.file_size:
            raise ValueError(
                f"size mismatch for {info.filename}: {len(payload)} != {info.file_size}"
            )
        if zlib.crc32(payload) & 0xFFFFFFFF != info.CRC:
            raise ValueError(f"CRC mismatch for {info.filename}")
        return payload

    def extract(self, member: str | zipfile.ZipInfo, destination: Path) -> Path:
        info = self._zip.getinfo(member) if isinstance(member, str) else member
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_bytes(self.read(info))
        temporary.replace(destination)
        return destination


def open_range_zip(url: str, **reader_kwargs) -> RangeZip:
    """Open ``url`` as a :class:`RangeZip` using an :class:`HttpRangeReader`."""
    return RangeZip(HttpRangeReader(url, **reader_kwargs))
