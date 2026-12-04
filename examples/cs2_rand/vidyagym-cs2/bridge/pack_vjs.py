"""Pack a JS source into a CS2 compiled-script container (.vjs_c): header + one DATA block."""
import struct
import sys
from pathlib import Path


def pack(src: bytes) -> bytes:
    n = len(src)
    head = struct.pack("<IHHII", 28 + n, 12, 4, 8, 1)  # file size, header ver, ver, table offset, blocks
    entry = b"DATA" + struct.pack("<II", 8, n)
    return head + entry + src


if __name__ == "__main__":
    Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True)
    Path(sys.argv[2]).write_bytes(pack(Path(sys.argv[1]).read_bytes()))
