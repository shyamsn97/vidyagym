"""Load built-in, user-supplied, checkpoint, or package teacher policies."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Any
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

    # Direct PyTorch checkpoint path: `--policy runs/cs2/policy.pt`
    if spec.endswith(".pt") and Path(spec).expanduser().is_file():
        load_pt_policy = importlib.import_module("vidyagym.train.policy").load_checkpoint_policy
        return load_pt_policy(env, path=spec)

    target = BUILTIN.get(spec, spec)
    query = ""
    if "?" in target:
        target, query = target.split("?", 1)
    location, sep, name = target.rpartition(":")
    if not sep or not location or not name:
        raise ValueError(
            f"policy {spec!r}: expected one of {sorted(BUILTIN)}, a .pt checkpoint path, "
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


def _import_attr_from_spec(spec: str) -> Any:
    if ":" in spec:
        target, attr = spec.rsplit(":", 1)
    else:
        target, attr = spec, None
    path = Path(target).expanduser()
    if path.is_file() and path.suffix == ".py":
        mod_name = f"_vidyagym_teacher_{abs(hash(str(path.resolve())))}"
        mspec = importlib.util.spec_from_file_location(mod_name, str(path.resolve()))
        if mspec is None or mspec.loader is None:
            raise ImportError(f"Could not load teacher file {path}")
        mod = importlib.util.module_from_spec(mspec)
        mspec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(target)
    if attr:
        return getattr(mod, attr)
    for candidate in ("make_teacher", "Teacher", "act", "teacher"):
        if hasattr(mod, candidate):
            return getattr(mod, candidate)
    raise AttributeError(
        f"Teacher module {target!r} has no make_teacher / Teacher / act / teacher symbol"
    )


def _discover_package_teacher(env_id: str, env: gym.Env | None = None) -> Any:
    plugin_mod = ""
    if env is not None:
        task = getattr(env.unwrapped, "task", None)
        if task is not None:
            plugin_mod = getattr(type(task), "__module__", "")
    if not plugin_mod:
        raise RuntimeError(
            f"Cannot auto-discover teacher for {env_id!r}; pass --teacher module:fn explicitly"
        )
    pkg_root = plugin_mod.rsplit(".", 1)[0] if "." in plugin_mod else plugin_mod
    return _import_attr_from_spec(f"{pkg_root}.teacher")


def _wrap_teacher_instance(obj: Any) -> Callable[[Any, dict[str, Any], Any], Any]:
    """Normalize any teacher object/function into `fn(obs, info, raw_env) -> action`."""
    if hasattr(obj, "act") and callable(obj.act):
        act_fn = obj.act
    elif callable(obj):
        act_fn = obj
    else:
        raise TypeError(f"Teacher {obj!r} must be callable or define `.act(...)`")
    try:
        params = list(inspect.signature(act_fn).parameters.values())
        positional = [
            p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == p.VAR_POSITIONAL for p in params)
        arity = 3 if has_varargs else len(positional)
    except (TypeError, ValueError):
        arity = 3

    def _call(obs: Any, info: dict[str, Any], raw_env: Any) -> Any:
        if arity <= 1:
            return act_fn(obs)
        if arity == 2:
            return act_fn(obs, info)
        return act_fn(obs, info, raw_env)

    _call.teacher_source = obj  # type: ignore[attr-defined]
    if hasattr(obj, "reset") and callable(obj.reset):
        _call.reset = obj.reset  # type: ignore[attr-defined]
    return _call


def load_teacher(spec: str | Callable[..., Any], env_id: str, env: gym.Env) -> Callable[..., Any]:
    """Resolve a teacher spec into a callable `teacher_fn(obs, info, raw_env) -> action`."""
    if callable(spec):
        obj = spec
    elif spec == "auto":
        obj = _discover_package_teacher(env_id, env)
    else:
        try:
            obj = _import_attr_from_spec(spec)
        except Exception:
            obj = load_policy(spec, env)

    if isinstance(obj, type):
        try:
            instance = obj(env.unwrapped)
        except TypeError:
            instance = obj()
        return _wrap_teacher_instance(instance)

    if callable(obj) and getattr(obj, "__name__", "") == "make_teacher":
        instance = obj(env.unwrapped)
        return _wrap_teacher_instance(instance)

    return _wrap_teacher_instance(obj)
