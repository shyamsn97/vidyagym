from __future__ import annotations

import json

import vidyagym
from vidyagym.gym.env import VidyaEnv
from vidyagym.gym.session import load_runs
from vidyagym.gym.traces import episodes, frames_path, read_trace
from vidyagym.gym.wrappers import Record, history_dir


def play(env, seeds, steps=200):
    for seed in seeds:
        env.reset(seed=seed)
        for _ in range(steps):
            _, _, terminated, truncated, _ = env.step(env.action_space.sample())
            if terminated or truncated:
                break


def test_make_records_every_episode_by_default(tmp_path, monkeypatch):
    monkeypatch.setenv("VIDYAGYM_HOME", str(tmp_path))
    env = vidyagym.make("dummy/counter")
    assert isinstance(env, Record) and isinstance(env.unwrapped, VidyaEnv)
    assert env.task is env.unwrapped.task
    play(env, [0, 1])
    env.close()
    directory = history_dir("dummy/counter")
    assert directory == tmp_path / "runs" / "dummy-counter"
    assert [p.name for p in env.saved] == ["dummy-counter-seed0.json", "dummy-counter-seed1.json"]
    for path, seed in zip(env.saved, [0, 1]):
        (reset, steps), = episodes(read_trace(path))
        assert reset["seed"] == seed and steps
        assert read_trace(path)[0]["type"] == "header"
    runs, outdated = load_runs(directory, "dummy/counter")
    assert [run["seed"] for run in runs] == [0, 1] and outdated == 0


def test_record_options(tmp_path):
    env = vidyagym.make("dummy/counter", record=tmp_path / "h", record_pixels=True)
    play(env, [3], steps=5)
    env.reset(seed=4)
    env.close()
    assert len(env.saved) == 1 and frames_path(env.saved[0]).is_file()
    assert json.loads(env.saved[0].read_text())["seed"] == 3
    bare = vidyagym.make("dummy/counter", record=False)
    try:
        assert isinstance(bare.unwrapped, VidyaEnv)
    finally:
        bare.close()
