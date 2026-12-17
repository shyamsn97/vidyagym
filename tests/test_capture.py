from __future__ import annotations

import numpy as np
import pytest

import vidyagym.runtime.capture.core as capture_core
from vidyagym.gym.env import with_frame
from vidyagym.package import load_manifest
from vidyagym.package.plugin import BoundGameOperations
from vidyagym.runtime.bridge import BridgeAdapter
from vidyagym.runtime.bridge.fake import ACTION_SPACE, OBSERVATION_SPACE, FakeBridgeServer
from vidyagym.runtime.capture import CaptureError, Frame, WindowCapture, crop_to_aspect, resize
from vidyagym.runtime.host.local import LocalHost
from vidyagym.schemas import AdapterConfig

from tests.test_bridge import COURSE, write_package


def window(id, pid, width=800, height=600, minimized=False):
    return {
        "id": id, "pid": pid, "app": "g", "title": "", "x": 0, "y": 0, "z": 0,
        "width": width, "height": height, "minimized": minimized, "focused": False,
    }


class Backend:
    def __init__(self, listed, images):
        self.listed = listed
        self.images = images

    def windows(self):
        return self.listed

    def capture(self, window_id):
        if window_id not in self.images:
            raise LookupError(window_id)
        image = self.images[window_id]
        return image.shape[1], image.shape[0], image.tobytes()


def test_resize_and_crop_the_title_bar_to_the_client_aspect():
    image = np.zeros((4, 4, 3), np.uint8)
    image[:2, :2] = 200
    down = resize(image, 2, 2)
    assert down.shape == (2, 2, 3) and down[0, 0, 0] == 200 and down[1, 1, 0] == 0
    assert resize(image, 8, 8).shape == (8, 8, 3)
    assert resize(np.zeros((1080, 1920, 3), np.uint8), 180, 320).shape == (180, 320, 3)
    image = np.zeros((750, 1280, 3), np.uint8)
    image[:30] = 255
    cropped = crop_to_aspect(image, 1280 / 720)
    assert cropped.shape[:2] == (720, 1280) and cropped.max() == 0
    assert crop_to_aspect(image[:700], 1280 / 720).shape[0] == 700


def test_game_window_is_the_largest_visible_one_in_the_process_tree(monkeypatch):
    listed = [
        window(1, 10, 1600, 900, minimized=True),
        window(2, 11, 1280, 720),
        window(3, 11, 300, 40),
        window(4, 99, 1920, 1080),
    ]
    monkeypatch.setattr(capture_core, "_backend", lambda: Backend(listed, {}))
    monkeypatch.setattr(capture_core, "descendants", lambda roots: {10, 11})
    assert capture_core.game_window([10])["id"] == 2
    monkeypatch.setattr(capture_core, "descendants", lambda roots: set())
    assert capture_core.game_window([10]) is None


def test_capture_refinds_a_recreated_window_and_scales(monkeypatch):
    rgba = np.full((40, 64, 4), 7, np.uint8)
    backend = Backend([window(5, 1)], {5: rgba})
    monkeypatch.setattr(capture_core, "_backend", lambda: backend)
    monkeypatch.setattr(capture_core, "descendants", lambda roots: set(roots))
    grabber = WindowCapture(lambda: [1], aspect=64 / 36)
    frame = grabber.grab((18, 32))
    assert frame.pixels.shape == (18, 32, 3) and frame.pixels.max() == 7
    backend.listed, backend.images = [window(6, 1)], {6: rgba}
    assert grabber.grab().window["id"] == 6
    backend.listed = []
    grabber.window = None
    with pytest.raises(CaptureError, match="no game window"):
        grabber.grab()


def test_bridge_adapter_pixels_come_from_the_window(tmp_path, monkeypatch):
    marker = np.full((16, 16, 3), 42, np.uint8)
    calls = []

    def fake_capture(self, package, *, port=None, shape=None, window=None):
        calls.append(shape)
        return Frame(marker, 0.0, {})

    monkeypatch.setattr(LocalHost, "capture", fake_capture)
    with FakeBridgeServer() as server:
        manifest = load_manifest(write_package(tmp_path, port=server.port))
        config = AdapterConfig(game=manifest.id, task="cross", options={"attach": True})
        adapter = BridgeAdapter(
            manifest.bridge_spec(),
            BoundGameOperations(manifest),
            observation_space=with_frame(OBSERVATION_SPACE, manifest.frame),
            action_space=ACTION_SPACE,
            config=config,
        )
        try:
            started = adapter.reset(seed=0, options=COURSE)
            observed = adapter.observe()
        finally:
            adapter.close()
    assert (started.observation["pixels"] == 42).all()
    assert (observed.observation["pixels"] == 42).all()
    assert calls == [(16, 16), (16, 16)]


def _write_fake_wsi_ring(path, w: int, h: int, fill: int, *, pid: int, seq: int = 2, t_ns: int = 1000):
    import struct

    stride = w * 3
    slot_bytes = stride * h
    hdr = struct.pack(
        capture_core._WSI_SHM_HEADER_FMT,
        capture_core._WSI_SHM_MAGIC,
        capture_core._WSI_SHM_VERSION,
        w,
        h,
        stride,
        slot_bytes,
        seq,
        t_ns,
        pid,
    ).ljust(capture_core._WSI_SHM_HEADER_BYTES, b"\x00")
    slot = np.full((h, w, 3), fill, dtype=np.uint8).tobytes()
    path.write_bytes(hdr + slot + slot)


def test_wsi_shm_discovers_wine_child_swapchain_by_pid(tmp_path, monkeypatch):
    import os

    my_pid = os.getpid()
    # Other process's ring (must be ignored)
    _write_fake_wsi_ring(tmp_path / "vidyagym-wsi-1111.shm", 128, 72, 10, pid=1, t_ns=9999)
    # Wine child swapchain XID (9999) owned by our game PID (top-level title XID is 5555)
    child_ring = tmp_path / "vidyagym-wsi-9999.shm"
    _write_fake_wsi_ring(child_ring, 128, 72, 123, pid=my_pid, seq=4, t_ns=5000)

    monkeypatch.setattr(capture_core, "_WSI_SHM_DIR", str(tmp_path))
    monkeypatch.setattr(capture_core.sys, "platform", "linux")
    monkeypatch.delenv("VIDYAGYM_CAPTURE_NO_WSI_SHM", raising=False)
    monkeypatch.setattr(capture_core, "descendants", lambda roots: {my_pid})
    backend = Backend([window(5555, my_pid, 1440, 1080)], {})  # X11 backend intentionally has no image!
    monkeypatch.setattr(capture_core, "_backend", lambda: backend)

    grabber = WindowCapture(lambda: [my_pid])
    frame = grabber.grab((36, 64))
    assert frame.backend == "wsi_shm"
    assert frame.pixels.shape == (36, 64, 3)
    assert int(frame.pixels.mean()) == 123
    assert grabber._wsi_shm is not None and grabber._wsi_shm.path == str(child_ring)
    grabber._wsi_shm.close()
