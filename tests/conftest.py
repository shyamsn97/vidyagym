import pytest


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("VIDYAGYM_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("VIDYAGYM_HOST_URL", raising=False)
