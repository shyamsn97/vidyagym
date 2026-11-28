import pytest

from vidyagym.runtime.bridge import fake
from vidyagym.runtime.host.local import LocalHost
from vidyagym.runtime.launch import guard as guard_module


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("VIDYAGYM_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("VIDYAGYM_HOST_URL", raising=False)
    monkeypatch.setattr(guard_module, "SETTLE_POLL_S", 0.01)


@pytest.fixture(autouse=True)
def fake_game_windows(tmp_path, monkeypatch):
    """Window capture reads the fake games' windows (see `vidyagym.bridge.fake`)."""

    windows = tmp_path / "windows"
    windows.mkdir()
    monkeypatch.setenv(fake.FAKE_WINDOWS, str(windows))

    def capture(self, package, *, port=None, shape=None, window=None):
        return fake.read_window(windows, port or self.package(package).port, shape)

    monkeypatch.setattr(LocalHost, "capture", capture)
