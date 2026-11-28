"""Native and Proton runtime readiness checks."""

from __future__ import annotations

import pytest

from vidyagym.runtime.launch import runtime
from vidyagym.package.manifest import load_manifest

MANIFEST = """\
id: native-game
platform: any
port: 7790
steam_app: 730
launch: ["game"]
tasks:
  main: play
"""


@pytest.fixture
def native_package(tmp_path):
    package = tmp_path / "workspace" / "vidyagym-native-game"
    package.mkdir(parents=True)
    (package / "vidyagym.yaml").write_text(MANIFEST)
    return package


def missing(report) -> list[str]:
    return [check.name for check in report.failed()]


def test_check_reports_native_steam_and_installed_app(native_package, monkeypatch):
    steam = native_package / "steam"
    steam.write_text("")
    monkeypatch.setattr(runtime, "native_steam_exe", lambda: str(steam))
    monkeypatch.setattr(
        runtime,
        "steam_games",
        lambda: [{"store": "steam", "appid": "730", "name": "Game", "path": "/game"}],
    )

    report = runtime.check(load_manifest(native_package))

    assert missing(report) == []


def test_check_reports_missing_steam_and_app(native_package, monkeypatch):
    monkeypatch.setattr(runtime, "native_steam_exe", lambda: None)
    monkeypatch.setattr(runtime, "steam_games", lambda: [])

    report = runtime.check(load_manifest(native_package))

    assert missing(report) == ["steam", "app"]


def test_setup_starts_native_steam(native_package, monkeypatch):
    started = []
    monkeypatch.setattr(runtime, "ensure_native_steam", lambda: started.append(True))
    monkeypatch.setattr(runtime, "native_steam_exe", lambda: "/steam")
    monkeypatch.setattr(
        runtime,
        "steam_games",
        lambda: [{"store": "steam", "appid": "730", "name": "Game", "path": "/game"}],
    )

    report = runtime.setup(load_manifest(native_package))

    assert started == [True]
    assert report.passed


def test_vidyaenv_reward_equals_sum_of_reward_terms():
    import numpy as np

    from vidyagym.gym.api import make

    env = make("dummy/counter", record=False)
    try:
        env.action_space.seed(7)
        env.reset(seed=7)
        for _ in range(10):
            _, reward, terminated, truncated, info = env.step(env.action_space.sample())
            replayed = float(sum(info.get("reward_terms", {}).values()))
            assert np.isclose(reward, replayed)
            if terminated or truncated:
                break
    finally:
        env.close()


def test_distinct_buffer_check_catches_reused_obs_and_numpy_arrays():
    import numpy as np
    import pytest

    from vidyagym.gym.qualification.runner import _check_distinct_buffers

    shared = np.zeros((4, 4), dtype=np.uint8)
    obs1 = {"pixels": shared, "text": "a"}
    obs2 = {"pixels": shared, "text": "b"}
    with pytest.raises(AssertionError, match="mutable numpy buffer"):
        _check_distinct_buffers(obs1, obs2, {"step": 0}, {"step": 1})

    info = {"step": 0}
    with pytest.raises(AssertionError, match="reused the previous info dict"):
        _check_distinct_buffers({"pixels": shared.copy()}, {"pixels": shared.copy()}, info, info)

    _check_distinct_buffers({"pixels": shared.copy()}, {"pixels": shared.copy()}, {"a": 1}, {"a": 2})
