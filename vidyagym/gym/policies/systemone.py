"""System One policy with swappable backends (TypeSafe Jev now, SGLang later).

`SystemOnePolicy` owns everything about the game:
- Builds the state from the observation (screen PNG scaled into [280, 1568] px + text).
- Builds Choice questions from `task.legal_actions(observation)` when present, or one question per
  control in the discrete `Dict` / `Discrete` action space, labeled from `ActionMap` bin tables.
- Maps the backend's answers back into the environment's action.

A backend implements one method: `answer(state, questions) -> {question_name: choice}`.
"""

from __future__ import annotations

import io
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import gymnasium as gym
import numpy as np

from vidyagym.gym.policies.base import Policy
from vidyagym.gym.policies.legal import legal_actions

INSTRUCTIONS = "Pick the action most likely to complete the task."
MIN_IMAGE_SIDE = 280
MAX_IMAGE_SIDE = 1568
IMAGES_HEADER = {"TypeSafe-Danger-Zone-Images": "true"}


@dataclass(frozen=True)
class ImagePayload:
    """Backend-agnostic encoded image placed inside a System One state dict."""

    data: bytes
    format: str = "png"


@dataclass(frozen=True)
class ChoiceQuestion:
    """One System One choice question."""

    instructions: str
    criteria: dict[str, str]


class SystemOneBackend(Protocol):
    """Any service that answers System One choice questions (Jev, OpenJev, SGLang, test fake)."""

    def answer(
        self,
        state: Any,
        questions: Mapping[str, ChoiceQuestion],
    ) -> dict[str, str]: ...


def prepare_frame_png(
    pixels: np.ndarray,
    *,
    min_side: int = MIN_IMAGE_SIDE,
    max_side: int = MAX_IMAGE_SIDE,
) -> bytes:
    """Encode an HxWx3 uint8 frame as PNG, scaled so both sides lie in [min_side, max_side]."""

    try:
        from PIL import Image as PILImage
    except ImportError as exc:
        raise RuntimeError(
            'Sending frames to Jev requires Pillow: pip install "vidyagym[jev]"'
        ) from exc

    arr = np.asarray(pixels, dtype=np.uint8)
    img = PILImage.fromarray(arr).convert("RGB")
    w, h = img.size
    scale = 1.0
    if min(w, h) < min_side:
        scale = min_side / min(w, h)
    if max(w, h) * scale > max_side:
        scale = max_side / max(w, h)
    if abs(scale - 1.0) > 1e-6:
        new_w = max(min_side, min(max_side, round(w * scale)))
        new_h = max(min_side, min(max_side, round(h * scale)))
        img = img.resize((new_w, new_h), PILImage.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _replace_images(value: Any, image_cls: Any) -> tuple[Any, bool]:
    if isinstance(value, ImagePayload):
        return image_cls(value.data), True
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        has_image = False
        for k, v in value.items():
            converted, found = _replace_images(v, image_cls)
            out[k] = converted
            has_image = has_image or found
        return out, has_image
    if isinstance(value, list):
        items = []
        has_image = False
        for v in value:
            converted, found = _replace_images(v, image_cls)
            items.append(converted)
            has_image = has_image or found
        return items, has_image
    return value, False


class TypeSafeBackend:
    """System One backend backed by `typesafe_sdk.TypeSafeClient` (hosted Jev or `/v1/systemone`)."""

    def __init__(
        self,
        *,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        client: Any = None,
    ):
        self.model = model
        self._base_url = base_url
        self._api_key = api_key
        self._client = client

    def _get_client(self) -> tuple[Any, Any, Any]:
        try:
            import typesafe_sdk
            from typesafe_sdk import Choice, TypeSafeClient
        except ImportError as exc:
            raise RuntimeError(
                'the jev policy requires typesafe-sdk>=0.7.6: pip install "vidyagym[jev]"'
            ) from exc
        image_cls = getattr(typesafe_sdk, "Image", None)
        if self._client is None:
            kwargs: dict[str, Any] = {}
            if self._base_url is not None:
                kwargs["base_url"] = self._base_url
            if self._api_key is not None:
                kwargs["api_key"] = self._api_key
            if self.model is not None:
                kwargs["model"] = self.model
            self._client = TypeSafeClient(**kwargs)
        return self._client, Choice, image_cls

    def answer(
        self,
        state: Any,
        questions: Mapping[str, ChoiceQuestion],
    ) -> dict[str, str]:
        client, choice_cls, image_cls = self._get_client()
        has_image = False
        if image_cls is not None:
            wire_state, has_image = _replace_images(state, image_cls)
        else:
            # Older typesafe-sdk without Image support: strip ImagePayload cleanly or error.
            if isinstance(state, dict) and any(
                isinstance(v, ImagePayload) for v in state.values()
            ):
                raise RuntimeError(
                    "installed typesafe-sdk does not support Image assets; "
                    'upgrade to typesafe-sdk>=0.7.6 (`pip install -U "typesafe-sdk>=0.7.6"`)'
                )
            wire_state = state
        wire_questions = {
            name: choice_cls(instructions=q.instructions, criteria=dict(q.criteria))
            for name, q in questions.items()
        }
        kwargs: dict[str, Any] = {}
        if self.model is not None:
            kwargs["model"] = self.model
        if has_image:
            kwargs["extra_headers"] = dict(IMAGES_HEADER)
        response = client.system_one(state=wire_state, questions=wire_questions, **kwargs)
        return {name: str(response.choices[name].choice).strip() for name in questions}


def _discrete_criteria(env: gym.Env, key: str, space: gym.spaces.Discrete) -> dict[str, str]:
    action_map = getattr(env, "action_map", None)
    if action_map is not None and key in getattr(action_map, "tables", {}):
        return action_map.bin_labels(key)
    if space.n == 2:
        return {"0": "release", "1": "hold"}
    return {str(i): f"option {i}" for i in range(int(space.n))}


class SystemOnePolicy:
    """Gymnasium policy that turns each observation into a System One request."""

    def __init__(
        self,
        env: gym.Env,
        backend: SystemOneBackend,
        *,
        instructions: str = INSTRUCTIONS,
        include_screen: bool = True,
    ):
        self.env = env
        self.backend = backend
        self.instructions = instructions
        self.include_screen = include_screen

    def _build_state(self, observation: Any) -> Any:
        if not isinstance(observation, dict):
            return str(observation)
        text = str(observation.get("text", ""))
        pixels = observation.get("pixels")
        if self.include_screen and isinstance(pixels, np.ndarray) and pixels.ndim == 3:
            png = prepare_frame_png(pixels)
            return {"screen": ImagePayload(png, format="png"), "text": text}
        return text

    def __call__(self, observation: Any) -> Any:
        moves = getattr(self.env, "legal_actions", None)
        if moves is None:
            task = getattr(self.env.unwrapped, "task", None)
            if task is not None and callable(getattr(task, "legal_actions", None)):
                moves = legal_actions(self.env, observation) or {}
        if moves is not None:
            if not moves:
                raise RuntimeError("legal_actions returned no moves")
            if len(moves) == 1:
                return next(iter(moves.values()))[0]
            state = self._build_state(observation)
            questions = {
                "action": ChoiceQuestion(
                    instructions=self.instructions,
                    criteria={move: desc for move, (_, desc) in moves.items()},
                )
            }
            answers = self.backend.answer(state, questions)
            choice = str(answers["action"]).strip()
            if choice not in moves:
                raise RuntimeError(f"System One chose {choice!r}, which is not a legal move")
            return moves[choice][0]

        space = self.env.action_space
        state = self._build_state(observation)
        if isinstance(space, gym.spaces.Dict):
            raw_mask = getattr(self.env, "action_mask", None)
            mask = raw_mask if isinstance(raw_mask, Mapping) else None
            active_raw = getattr(self.env, "active_controls", None)
            if not active_raw:
                active_raw = getattr(self.env.unwrapped, "active_controls", None)
            active_set = set(active_raw) if active_raw else None
            noop_raw = getattr(self.env, "noop_action", None)
            if not isinstance(noop_raw, Mapping):
                noop_raw = getattr(self.env.unwrapped, "noop_action", None)
            noop_map = noop_raw if isinstance(noop_raw, Mapping) else {}

            questions: dict[str, ChoiceQuestion] = {}
            fixed: dict[str, int] = {}
            for key, sub in space.spaces.items():
                if not isinstance(sub, gym.spaces.Discrete):
                    raise RuntimeError(
                        f"action {key!r} is {type(sub).__name__}; SystemOnePolicy needs a "
                        "discrete action space (the default in vidyagym.make())"
                    )
                if mask is not None and key in mask:
                    allowed = [i for i, ok in enumerate(mask[key]) if bool(ok)]
                    if len(allowed) == 1:
                        fixed[key] = allowed[0]
                        continue
                    criteria = _discrete_criteria(self.env, key, sub)
                    if allowed:
                        allowed_str = {str(i) for i in allowed}
                        criteria = {k: v for k, v in criteria.items() if k in allowed_str}
                elif active_set is not None and key not in active_set:
                    default_val = noop_map.get(key, 0)
                    fixed[key] = int(np.asarray(default_val).item())
                    continue
                else:
                    criteria = _discrete_criteria(self.env, key, sub)
                questions[key] = ChoiceQuestion(
                    instructions=f"{self.instructions} Choose control `{key}`.",
                    criteria=criteria,
                )
            action: dict[str, int] = dict(fixed)
            if questions:
                answers = self.backend.answer(state, questions)
                for key, q in questions.items():
                    choice = str(answers[key]).strip()
                    if choice not in q.criteria:
                        raise RuntimeError(
                            f"System One chose {choice!r} for {key!r}, not in {sorted(q.criteria)}"
                        )
                    action[key] = int(choice)
            return action

        if isinstance(space, gym.spaces.Discrete):
            criteria = {str(i): f"action {i}" for i in range(int(space.n))}
            answers = self.backend.answer(
                state,
                {"action": ChoiceQuestion(instructions=self.instructions, criteria=criteria)},
            )
            choice = str(answers["action"]).strip()
            if choice not in criteria:
                raise RuntimeError(
                    f"System One chose {choice!r}, not in {sorted(criteria)}"
                )
            return int(choice)

        raise RuntimeError(
            f"unsupported action space {type(space).__name__}; expected Discrete or Dict of Discrete"
        )


def systemone_policy(
    env: gym.Env,
    backend: SystemOneBackend,
    *,
    instructions: str = INSTRUCTIONS,
    include_screen: bool = True,
) -> Policy:
    return SystemOnePolicy(
        env, backend, instructions=instructions, include_screen=include_screen
    )


__all__ = [
    "ChoiceQuestion",
    "INSTRUCTIONS",
    "ImagePayload",
    "SystemOneBackend",
    "SystemOnePolicy",
    "TypeSafeBackend",
    "prepare_frame_png",
    "systemone_policy",
]
