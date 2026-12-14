# SPDX-License-Identifier: GPL-3.0-or-later
"""Fetch Lichess database files without storing them.

The monthly dumps on database.lichess.org are written by ``pzstd``: a sequence
of independent zstd frames of about 4.7 MB (compressed) each, every one
preceded by a 12-byte *skippable* frame whose payload is the size of the next
frame. That makes any point of a 30 GB month decodable on its own: start a
range request anywhere, scan forward to the next skippable header, and decode
whole frames from there. A frame boundary may fall in the middle of a game, so
the caller drops the partial game at each end of a slice.

Each request streams; nothing is written to disk unless a cache folder is
given (for development; ``make data-small`` does not use one).

Measured from this Mac (2026-12): about 0.3-0.7 MB/s per connection, and
the server throttles more than two parallel connections, so slices are
fetched at most two at a time.
"""

import hashlib
import io
import struct
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import zstandard

BASE_URL = "https://database.lichess.org/standard"
USER_AGENT = "chess-nn dataprep (+https://github.com/patrickspencer/chess-nn)"

SKIPPABLE_MAGIC = b"\x50\x2a\x4d\x18"
ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
SKIPPABLE_HEADER = 12  # magic, payload size (= 4), payload (= next frame's size)


def month_url(month: str, base: str = BASE_URL) -> str:
    return f"{base}/lichess_db_standard_rated_{month}.pgn.zst"


@dataclass
class RemoteFile:
    url: str
    size: int
    last_modified: str


@dataclass
class Slice:
    """Whole frames fetched from one point of a remote file."""

    url: str
    start: int  # offset of the first skippable header
    end: int  # offset just past the last frame
    frames: int
    sha256: str  # of the compressed bytes [start, end)
    data: bytes  # decompressed text

    def describe(self) -> dict:
        return {"start": self.start, "end": self.end, "frames": self.frames, "sha256": self.sha256}


def client() -> httpx.Client:
    return httpx.Client(
        headers={"User-Agent": USER_AGENT},
        timeout=httpx.Timeout(60.0, connect=30.0),
        follow_redirects=True,
    )


def head(cl: httpx.Client, url: str) -> RemoteFile:
    r = cl.head(url)
    r.raise_for_status()
    return RemoteFile(url, int(r.headers["content-length"]), r.headers.get("last-modified", ""))


def find_frame_header(buf: bytes, pos: int = 0) -> int:
    """Offset of the next skippable header followed by a zstd frame, or -1."""
    while True:
        i = buf.find(SKIPPABLE_MAGIC, pos)
        if i < 0 or i + SKIPPABLE_HEADER + 4 > len(buf):
            return -1
        size_field = struct.unpack_from("<I", buf, i + 4)[0]
        if size_field == 4 and buf[i + SKIPPABLE_HEADER : i + SKIPPABLE_HEADER + 4] == ZSTD_MAGIC:
            return i
        pos = i + 1


def _stream_range(
    cl: httpx.Client,
    url: str,
    start: int,
    end: int | None,
    retries: int = 5,
    progress=None,
):
    """Yield chunks of bytes [start, end) (end None = to the end), resuming on errors.

    ``progress`` (optional) gets ``add_bytes(n)`` for each chunk and
    ``retry(message)`` before each retry.
    """
    pos = start
    for attempt in range(retries + 1):
        rng = f"bytes={pos}-" if end is None else f"bytes={pos}-{end - 1}"
        try:
            with cl.stream("GET", url, headers={"Range": rng}) as r:
                if r.status_code != 206:
                    raise httpx.HTTPStatusError(
                        f"expected 206 for range request, got {r.status_code}",
                        request=r.request,
                        response=r,
                    )
                for chunk in r.iter_bytes(1 << 16):
                    pos += len(chunk)
                    if progress is not None:
                        progress.add_bytes(len(chunk))
                    yield chunk
            return
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            if attempt == retries:
                raise
            if progress is not None:
                progress.retry(f"{type(exc).__name__}: {exc}; retry {attempt + 1}/{retries}")
            time.sleep(2 + 4 * attempt)


def fetch_frames(
    cl: httpx.Client,
    url: str,
    offset: int,
    n_frames: int,
    cache: Path | None = None,
    progress=None,
) -> Slice:
    """Fetch ``n_frames`` whole frames starting at the first frame at or after ``offset``."""
    if cache is not None:
        cached = cache / f"{Path(url).name}.{offset}.{n_frames}.zst"
        if cached.exists():
            raw = cached.read_bytes()
            start = int(cached.with_suffix(".start").read_text())
            if progress is not None:
                progress.add_bytes(len(raw))
            return _decode_slice(url, start, raw, n_frames)

    buf = bytearray()
    start = -1
    need = None  # total bytes needed from `start`, once known
    stream = _stream_range(cl, url, offset, None, progress=progress)
    try:
        for chunk in stream:
            buf += chunk
            if start < 0:
                i = find_frame_header(buf)
                if i < 0:
                    # keep a tail in case a header straddles chunks
                    drop = max(0, len(buf) - (SKIPPABLE_HEADER + 4))
                    offset += drop
                    del buf[:drop]
                    continue
                start = offset + i
                del buf[:i]
            # walk the frame chain as far as the buffer allows
            need = _frames_length(buf, n_frames)
            if need is not None and len(buf) >= need:
                break
    finally:
        stream.close()
    if start < 0 or need is None or len(buf) < need:
        raise RuntimeError(f"{url}: could not read {n_frames} frames from offset {offset}")
    raw = bytes(buf[:need])
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(raw)
        cached.with_suffix(".start").write_text(str(start))
    return _decode_slice(url, start, raw, n_frames)


def _frames_length(buf: bytes, n_frames: int) -> int | None:
    """Bytes from buf[0] spanning ``n_frames`` (skippable header + frame) pairs.

    Returns None while the buffer is too short to know. The last frame of a
    file has no following header, so a short read at end of file is handled
    by the caller.
    """
    pos = 0
    for _ in range(n_frames):
        if pos + SKIPPABLE_HEADER > len(buf):
            return None
        if buf[pos : pos + 4] != SKIPPABLE_MAGIC:
            raise RuntimeError("lost the frame chain: expected a skippable frame header")
        (frame_size,) = struct.unpack_from("<I", buf, pos + 8)
        pos += SKIPPABLE_HEADER + frame_size
    return pos


def _decode_slice(url: str, start: int, raw: bytes, n_frames: int) -> Slice:
    data = decompress_all(raw)
    return Slice(url, start, start + len(raw), n_frames, hashlib.sha256(raw).hexdigest(), data)


def decompress_all(raw: bytes) -> bytes:
    """Decompress every frame in ``raw`` (skippable frames are ignored)."""
    dctx = zstandard.ZstdDecompressor()
    with dctx.stream_reader(io.BytesIO(raw), read_across_frames=True) as reader:
        return reader.read()


def fetch_whole(
    cl: httpx.Client, url: str, cache: Path | None = None, progress=None
) -> tuple[bytes, str, int]:
    """Download a small file entirely (the ``tiny`` recipe). Returns (text, sha256, size)."""
    if cache is not None:
        cached = cache / Path(url).name
        if cached.exists():
            raw = cached.read_bytes()
            return decompress_all(raw), hashlib.sha256(raw).hexdigest(), len(raw)
    raw = b"".join(_stream_range(cl, url, 0, None, progress=progress))
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        (cache / Path(url).name).write_bytes(raw)
    return decompress_all(raw), hashlib.sha256(raw).hexdigest(), len(raw)


def slice_offsets(size: int, n_slices: int) -> list[int]:
    """Start offsets spread evenly over a file: size * (i + 0.5) / n."""
    return [int(size * (i + 0.5) / n_slices) for i in range(n_slices)]
