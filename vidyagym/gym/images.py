"""PNG primitives shared by static and animated image writers."""

from __future__ import annotations

import struct
import zlib


def png_chunk(kind: bytes, data: bytes) -> bytes:
    """Encode one PNG chunk, including its length and CRC."""

    body = kind + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))


__all__ = ["png_chunk"]
