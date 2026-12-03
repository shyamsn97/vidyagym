"""Load built-in or user-supplied policy factories."""

import importlib
import importlib.util
from pathlib import Path
from urllib.parse import parse_qsl

import gymnasium as gym

from .base import Policy

BUILTIN = {
    "random": "vidyagym.gym.policies:random_policy",
    "legal": "vidyagym.gym.policies:legal_policy",
    "jev": "vidyagym.gym.policies.jev:jev",
}


def load_policy(spec: str, env: gym.Env) -> Policy:
    """The policy `spec` names, built for `env`."""

    # Direct SB3 checkpoint path: `--policy runs/cs2-ppo/best_model.zip`
    if spec.endswith(".zip") and Path(spec).expanduser().is_file():
        from vidyagym.train.policy import load as load_sb3_policy

        return load_sb3_policy(env, path=spec)

    target = BUILTIN.get(spec, spec)
    query = ""
    if "?" in target:
        target, query = target.split("?", 1)
    location, sep, name = target.rpartition(":")
    if not sep or not location or not name:
        raise ValueError(
            f"policy {spec!r}: expected one of {sorted(BUILTIN)}, a .zip checkpoint path, "
            "module:factory, or path/to/file.py:factory"
        )
    if location.endswith(".py"):
        path = Path(location).resolve()
        module_spec = importlib.util.spec_from_file_location(f"_vidyagym_policy_{path.stem}", path)
        if module_spec is None or module_spec.loader is None:
            raise ValueError(f"policy {spec!r}: cannot load {path}")
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(location)
    factory = getattr(module, name, None)
    if not callable(factory):
        raise ValueError(f"policy {spec!r}: {location} has no callable {name!r}")
    kwargs = dict(parse_qsl(query)) if query else {}
    return factory(env, **kwargs)

