"""Pixels from a game's window."""

from __future__ import annotations

import mmap
import os
import struct
import subprocess
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

MIN_SIDE = 64
_WSI_SHM_MAGIC = 0x56474652  # 'VGFR'
_WSI_SHM_VERSION = 1
_WSI_SHM_HEADER_BYTES = 64
_WSI_SHM_HEADER_FMT = "<IIIIIIQQI"  # magic, ver, w, h, stride, slot_bytes, seq, t_ns, pid


_WSI_SHM_DIR = "/dev/shm"
_WSI_SHM_PREFIX = "vidyagym-wsi-"
_WSI_SHM_SUFFIX = ".shm"


def _peek_wsi_shm_header(path: str) -> tuple[int, int, int, int, int] | None:
    """Return `(w, h, seq, t_ns, pid)` if `path` is a live valid VidyaGym WSI ring."""
    try:
        st = os.stat(path)
        if st.st_size < _WSI_SHM_HEADER_BYTES:
            return None
        with open(path, "rb") as fh:
            raw = fh.read(_WSI_SHM_HEADER_BYTES)
    except OSError:
        return None
    if len(raw) < _WSI_SHM_HEADER_BYTES:
        return None
    magic, ver, w, h, stride, slot_bytes, seq, t_ns, pid = struct.unpack_from(
        _WSI_SHM_HEADER_FMT, raw, 0
    )
    if (
        magic != _WSI_SHM_MAGIC
        or ver != _WSI_SHM_VERSION
        or w < MIN_SIDE
        or h < MIN_SIDE
        or stride != w * 3
        or slot_bytes != stride * h
        or seq == 0
        or _WSI_SHM_HEADER_BYTES + slot_bytes * 2 > st.st_size
    ):
        return None
    if pid > 0:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return None
        except PermissionError:
            pass
    return w, h, seq, t_ns, pid


def _find_wsi_shm_for_pids(
    window_id: int, owned_pids: set[int], *, shm_dir: str | None = None
) -> str | None:
    """Resolve the WSI `/dev/shm` ring for a game window.

    Checks the exact `window_id` first (native Vulkan), then falls back to any live
    `vidyagym-wsi-*.shm` ring owned by a PID in `owned_pids` (Wine/Proton DXVK presents
    through a child swapchain window whose XID differs from the top-level title window).
    """
    base_dir = _WSI_SHM_DIR if shm_dir is None else shm_dir
    direct = os.path.join(base_dir, f"{_WSI_SHM_PREFIX}{int(window_id)}{_WSI_SHM_SUFFIX}")
    if _peek_wsi_shm_header(direct) is not None:
        return direct
    if not owned_pids:
        return None
    try:
        entries = os.listdir(base_dir)
    except OSError:
        return None
    best: tuple[tuple[int, int], str] | None = None
    for name in entries:
        if not (name.startswith(_WSI_SHM_PREFIX) and name.endswith(_WSI_SHM_SUFFIX)):
            continue
        candidate = os.path.join(base_dir, name)
        hdr = _peek_wsi_shm_header(candidate)
        if hdr is None:
            continue
        w, h, _seq, t_ns, pid = hdr
        if pid not in owned_pids:
            continue
        rank = (t_ns, w * h)
        if best is None or rank > best[0]:
            best = (rank, candidate)
    return best[1] if best is not None else None


class _WsiShmReader:
    """Zero-X11 reader for double-buffered `/dev/shm/vidyagym-wsi-<win_id>.shm` (~0.1-0.3 ms)."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._fd: int | None = None
        self._mm: mmap.mmap | None = None
        self._size: int = 0
        self._inode: int | None = None

    def close(self) -> None:
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception:
                pass
            self._mm = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            except Exception:
                pass
            self._fd = None
        self._size = 0
        self._inode = None

    def _ensure_mapped(self) -> mmap.mmap | None:
        try:
            st = os.stat(self.path)
        except OSError:
            self.close()
            return None
        if st.st_size < _WSI_SHM_HEADER_BYTES:
            return None
        if self._mm is not None and self._inode == st.st_ino and self._size == st.st_size:
            return self._mm
        self.close()
        try:
            fd = os.open(self.path, os.O_RDONLY)
            mm = mmap.mmap(fd, st.st_size, access=mmap.ACCESS_READ)
        except OSError:
            return None
        self._fd = fd
        self._mm = mm
        self._size = st.st_size
        self._inode = st.st_ino
        return mm

    def read(self) -> np.ndarray | None:
        mm = self._ensure_mapped()
        if mm is None:
            return None
        for _ in range(3):
            magic, ver, w, h, stride, slot_bytes, seq1, _t_ns, pid = struct.unpack_from(
                _WSI_SHM_HEADER_FMT, mm, 0
            )
            if (
                magic != _WSI_SHM_MAGIC
                or ver != _WSI_SHM_VERSION
                or w == 0
                or h == 0
                or stride != w * 3
                or slot_bytes != stride * h
                or seq1 == 0
                or _WSI_SHM_HEADER_BYTES + slot_bytes * 2 > self._size
            ):
                return None
            if pid > 0:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    self.close()
                    return None
                except PermissionError:
                    pass
            offset = _WSI_SHM_HEADER_BYTES + int(seq1 & 1) * slot_bytes
            arr = np.frombuffer(mm, dtype=np.uint8, count=slot_bytes, offset=offset).reshape(h, w, 3).copy()
            seq2 = struct.unpack_from("<Q", mm, 24)[0]
            if seq1 == seq2:
                return arr
        return None


class CaptureError(RuntimeError):
    """The game window could not be found or captured."""


def _backend():
    try:
        import vidyagym_capture
    except ImportError as exc:
        raise CaptureError(
            "window capture needs the vidyagym-capture extension: "
            "`pip install vidyagym-capture` (or `maturin develop -r` in capture/)"
        ) from exc
    return vidyagym_capture


def windows() -> list[dict[str, Any]]:
    """Every window xcap sees, front to back."""

    try:
        return list(_backend().windows())
    except RuntimeError as exc:
        if isinstance(exc, CaptureError):
            raise
        raise CaptureError(f"listing windows failed: {exc}{_permission_hint()}") from exc


def _permission_hint() -> str:
    if sys.platform == "darwin":
        return (
            " (macOS: allow Screen Recording for the app running VidyaGym in System Settings > "
            "Privacy & Security, then restart it)"
        )
    return ""


def descendants(roots: Iterable[int]) -> set[int]:
    """`roots` and every process under them."""

    found = {int(p) for p in roots}
    if not found:
        return found
    out = subprocess.run(["ps", "-axo", "pid=,ppid="], capture_output=True, text=True).stdout
    children: dict[int, list[int]] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            children.setdefault(int(parts[1]), []).append(int(parts[0]))
    stack = list(found)
    while stack:
        for child in children.get(stack.pop(), []):
            if child not in found:
                found.add(child)
                stack.append(child)
    return found


def game_window(pids: Iterable[int]) -> dict[str, Any] | None:
    """The largest visible window owned by `pids` or their children."""

    owners = descendants(pids)
    mine = [
        w
        for w in windows()
        if w["pid"] in owners
        and not w["minimized"]
        and min(w["width"], w["height"]) >= MIN_SIDE
    ]
    return max(mine, key=lambda w: w["width"] * w["height"], default=None)


def crop_to_aspect(image: np.ndarray, aspect: float | None) -> np.ndarray:
    """Drop rows from the top (the title bar) until width / height is `aspect`."""

    if not aspect:
        return image
    height, width = image.shape[:2]
    content = round(width / aspect)
    if 0 < content < height:
        return image[height - content :]
    return image


def resize(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """Area-average down (nearest up) to `height` x `width` (uses Rust fast path when available)."""

    h, w = image.shape[:2]
    if (h, w) == (height, width):
        return image
    if image.ndim == 3 and image.shape[2] == 3 and image.dtype == np.uint8:
        try:
            fn = getattr(_backend(), "resize_rgb", None)
            if callable(fn):
                buf = np.ascontiguousarray(image).tobytes()
                out = fn(buf, h, w, int(height), int(width))
                return np.frombuffer(out, dtype=np.uint8).reshape(int(height), int(width), 3).copy()
        except Exception:
            pass
    if h < height or w < width:
        rows = (np.arange(height) * h // height)[:, None]
        cols = np.arange(width) * w // width
        return image[rows, cols]
    rows = np.arange(height) * h // height
    cols = np.arange(width) * w // width
    summed = np.add.reduceat(np.add.reduceat(image.astype(np.uint32), rows, 0), cols, 1)
    counts = np.diff(np.append(rows, h))[:, None] * np.diff(np.append(cols, w))[None, :]
    return (summed // counts[..., None]).astype(np.uint8)


@dataclass
class Frame:
    pixels: np.ndarray
    """RGB, `(height, width, 3)` uint8."""

    t: float
    """`time.perf_counter()` halfway through the capture."""

    window: dict[str, Any]
    backend: str | None = None
    """Capture path that produced this frame, when known."""


class WindowCapture:
    """Capture a game's window, re-finding it when it is recreated."""

    def __init__(self, pids, aspect: float | None = None):
        self.pids = pids
        self.aspect = aspect
        self.window: dict[str, Any] | None = None
        self._wsi_shm: _WsiShmReader | None = None

    def _try_grab_wsi_shm(
        self, window: dict[str, Any], shape: tuple[int, int] | None
    ) -> Frame | None:
        if sys.platform != "linux" or os.environ.get("VIDYAGYM_CAPTURE_NO_WSI_SHM"):
            return None
        wid = int(window["id"])
        sent = time.perf_counter()
        image = self._wsi_shm.read() if self._wsi_shm is not None else None
        if image is None:
            owned = descendants(list(self.pids()))
            if window.get("pid"):
                owned.add(int(window["pid"]))
            path = _find_wsi_shm_for_pids(wid, owned)
            if path is None:
                if self._wsi_shm is not None:
                    self._wsi_shm.close()
                    self._wsi_shm = None
                return None
            if self._wsi_shm is None or self._wsi_shm.path != path:
                if self._wsi_shm is not None:
                    self._wsi_shm.close()
                self._wsi_shm = _WsiShmReader(path)
            sent = time.perf_counter()
            image = self._wsi_shm.read()
            if image is None:
                return None
        t = (sent + time.perf_counter()) / 2
        image = crop_to_aspect(image, self.aspect)
        if shape is not None:
            image = resize(image, *shape)
        return Frame(np.ascontiguousarray(image), t, window, backend="wsi_shm")

    def find(self) -> dict[str, Any]:
        last_exc: CaptureError | None = None
        for attempt in range(4):
            roots = list(self.pids())
            try:
                window = game_window(roots)
            except CaptureError as exc:
                last_exc = exc
                window = None
            if window is not None:
                self.window = window
                return window
            if attempt < 3:
                time.sleep(0.25)
        if last_exc is not None:
            raise last_exc
        owned = sorted(descendants(list(self.pids())))
        raise CaptureError(
            f"no game window found for processes {owned or '(none running)'}; the game "
            "may still be starting, be minimized, or draw no window of its own"
            + _permission_hint()
        )

    def grab(self, shape: tuple[int, int] | None = None) -> Frame:
        """The window now, scaled to `shape` = `(height, width)` if given."""

        window = self.window or self.find()

        # Tier 0 (Linux/Modal Vulkan/DXVK): direct /dev/shm frame ring (~0.1-0.3 ms, zero X11)
        shm_frame = self._try_grab_wsi_shm(window, shape)
        if shm_frame is not None:
            return shm_frame

        backend = _backend()
        capture_rgb = getattr(backend, "capture_rgb", None)
        out_h, out_w = (int(shape[0]), int(shape[1])) if shape is not None else (None, None)

        def _call(wid: int) -> tuple[int, int, bytes, bool]:
            if callable(capture_rgb):
                w, h, data = capture_rgb(wid, self.aspect, out_h, out_w)
                return w, h, data, True
            w, h, data = backend.capture(wid)
            return w, h, data, False

        sent = time.perf_counter()
        try:
            width, height, data, is_rgb = _call(window["id"])
        except LookupError:
            window = self.find()
            shm_frame = self._try_grab_wsi_shm(window, shape)
            if shm_frame is not None:
                return shm_frame
            sent = time.perf_counter()
            width, height, data, is_rgb = _call(window["id"])
        except RuntimeError as exc:
            raise CaptureError(f"capturing the game window failed: {exc}") from exc
        t = (sent + time.perf_counter()) / 2
        if width == 0 or height == 0:
            raise CaptureError("the game window captured as an empty image" + _permission_hint())
        source = "x11" if sys.platform == "linux" else "native"
        if is_rgb:
            image = np.frombuffer(data, np.uint8).reshape(height, width, 3).copy()
            return Frame(image, t, window, backend=source)
        image = np.frombuffer(data, np.uint8).reshape(height, width, 4)[..., :3]
        image = crop_to_aspect(image, self.aspect)
        if shape is not None:
            image = resize(image, *shape)
        return Frame(np.ascontiguousarray(image), t, window, backend=source)

