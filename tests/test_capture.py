from __future__ import annotations

import numpy as np
import pytest

import vidyagym.capture as capture
from vidyagym.bridge import BridgeAdapter
from vidyagym.bridge.fake import ACTION_SPACE, OBSERVATION_SPACE, FakeBridgeServer
from vidyagym.capture import CaptureError, Frame, WindowCapture, crop_to_aspect, resize
from vidyagym.host import HostServer, RemoteHost, auto_approve
from vidyagym.host.local import LocalHost
from vidyagym.package import load_manifest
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


def test_resize_averages_down_and_repeats_up():
    image = np.zeros((4, 4, 3), np.uint8)
    image[:2, :2] = 200
    down = resize(image, 2, 2)
    assert down.shape == (2, 2, 3) and down[0, 0, 0] == 200 and down[1, 1, 0] == 0
    assert resize(image, 8, 8).shape == (8, 8, 3)
    assert resize(np.zeros((1080, 1920, 3), np.uint8), 180, 320).shape == (180, 320, 3)


def test_crop_drops_the_title_bar_to_the_client_aspect():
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
    monkeypatch.setattr(capture, "_backend", lambda: Backend(listed, {}))
    monkeypatch.setattr(capture, "descendants", lambda roots: {10, 11})
    assert capture.game_window([10])["id"] == 2
    monkeypatch.setattr(capture, "descendants", lambda roots: set())
    assert capture.game_window([10]) is None


def test_capture_refinds_a_recreated_window_and_scales(monkeypatch):
    rgba = np.full((40, 64, 4), 7, np.uint8)
    backend = Backend([window(5, 1)], {5: rgba})
    monkeypatch.setattr(capture, "_backend", lambda: backend)
    monkeypatch.setattr(capture, "descendants", lambda roots: set(roots))
    grabber = WindowCapture(lambda: [1], aspect=64 / 36)
    frame = grabber.grab((18, 32))
    assert frame.pixels.shape == (18, 32, 3) and frame.pixels.max() == 7
    backend.listed, backend.images = [window(6, 1)], {6: rgba}
    assert grabber.grab().window["id"] == 6
    backend.listed = []
    grabber.window = None
    with pytest.raises(CaptureError, match="no game window"):
        grabber.grab()


def test_window_pixels_replace_bridge_pixels(tmp_path, monkeypatch):
    marker = np.full((16, 16, 3), 42, np.uint8)
    calls = []

    def fake_capture(self, package, *, port=None, shape=None, window=None):
        calls.append(shape)
        return Frame(marker, 0.0, {})

    monkeypatch.setattr(LocalHost, "capture", fake_capture)
    with FakeBridgeServer() as server:
        manifest = load_manifest(write_package(tmp_path, port=server.port))
        manifest = manifest.model_copy(update={"pixels": "window"})
        config = AdapterConfig(game=manifest.id, task="cross", options={"attach": True})
        adapter = BridgeAdapter(
            manifest,
            observation_space=OBSERVATION_SPACE,
            action_space=ACTION_SPACE,
            config=config,
        )
        try:
            started = adapter.reset(seed=0, options={**COURSE, "frame": [16, 16]})
            observed = adapter.observe()
        finally:
            adapter.close()
    assert (started.observation["pixels"] == 42).all()
    assert (observed.observation["pixels"] == 42).all()
    assert calls == [(16, 16), (16, 16)]


def test_sandbox_captures_through_the_host_service(tmp_path, monkeypatch):
    marker = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    monkeypatch.setattr(
        LocalHost, "capture", lambda self, package, **kw: Frame(marker, 0.0, {"id": 9})
    )
    workspace = tmp_path / "ws"
    write_package(workspace / "vidyagym-fakejump")
    server = HostServer(workspace, approve=auto_approve, log=lambda message: None).start()
    try:
        frame = RemoteHost(server.url, server.token).capture("fakejump", shape=(2, 3))
    finally:
        server.stop()
    assert (frame.pixels == marker).all() and frame.window == {"id": 9}
