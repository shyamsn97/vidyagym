"""One policy decision on a real environment or a frozen learned environment."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import gymnasium as gym
import numpy as np

from vidyagym.data.codec import ActionCodec, single_agent_action_space


@dataclass(frozen=True)
class PolicySpec:
    """Version task_id when observation semantics, reward rules or action units change."""

    task_id: str
    control_hz: int
    pixels: bool = True
    state_dim: int = 0
    delta_controls: tuple[str, ...] = ()  # total displacement per decision
    tap_controls: tuple[str, ...] = ()  # binary one-shot buttons


class DecisionEnv(gym.Wrapper):
    """Expose only actor inputs and step once per decision, regardless of backend.

    step_hz is the underlying tick rate BEFORE grouping. For a chunked video
    world this is RGB FPS; for state-only rollouts it is the state update rate.
    """

    def __init__(
        self,
        env: gym.Env,
        spec: PolicySpec,
        *,
        step_hz: int,
        project_state: Callable[[str, Any], np.ndarray] | None = None,
    ):
        super().__init__(env)
        if (
            not spec.task_id
            or spec.state_dim < 0
            or not (spec.pixels or spec.state_dim)
        ):
            raise ValueError(
                "A versioned task and at least one actor input are required"
            )
        if (
            not isinstance(step_hz, int)
            or not isinstance(spec.control_hz, int)
            or (step_hz <= 0 or spec.control_hz <= 0 or step_hz % spec.control_hz)
        ):
            raise ValueError(
                "step_hz must be a positive integer multiple of control_hz"
            )
        if spec.state_dim and project_state is None:
            raise ValueError("State policies need an explicit per-agent project_state")
        self.repeat = step_hz // spec.control_hz
        self.policy_spec = spec
        self.project_state = project_state
        self.agents, space = single_agent_action_space(env)
        self.codec = ActionCodec(space)
        self.keyed = isinstance(env.action_space, gym.spaces.Dict) and all(
            aid in env.action_space.spaces for aid in self.agents
        )
        if len(self.agents) > 1 and not self.keyed:
            raise ValueError("Expected agent-keyed actions")
        if self.keyed and any(env.action_space[a] != space for a in self.agents):
            raise ValueError("Shared actors require identical action spaces")
        self.deltas = [
            self.codec.cont_names.index(name) for name in spec.delta_controls
        ]
        self.taps = [self.codec.disc_names.index(name) for name in spec.tap_controls]
        if any(self.codec.disc_heads[i] != 2 for i in self.taps):
            raise ValueError("Tap controls must be binary")
        continuous = [
            leaf
            for leaf in self.codec.leaves
            if leaf.kind == "box"
            for _ in range(leaf.sizes[0])
        ]
        if any(
            not np.issubdtype(continuous[i].dtype, np.floating) for i in self.deltas
        ):
            raise ValueError(
                "Relative controls must be floating point to split across ticks"
            )
        self.policy_contract = {**asdict(spec), "agents": self.agents}
        # Do not import the optional video stack on the deployment machine.
        backend = env.unwrapped
        self._chunked = False
        if hasattr(backend, "step_sequence") and hasattr(backend, "model"):
            self._chunked = backend.mode != "state"
            if self._chunked and backend is not env:
                raise ValueError("Apply DecisionEnv directly to the video world before other wrappers")
            if self._chunked and (
                self.repeat != backend.temporal_chunk or self.repeat != backend.group
            ):
                raise ValueError(
                    "Video transfer requires group = step_hz / control_hz = one full latent"
                )
            cfg = backend.model.config
            if getattr(cfg, "outcomes_validated", None) is False:
                raise ValueError("Policy transfer requires validated reward and termination predictions")
            if (
                tuple(cfg.disc_heads) != self.codec.disc_heads
                or cfg.cont_dim != self.codec.cont_dim
            ):
                raise ValueError("Action dimensions differ from world model")
            for field in ("disc_names", "cont_names"):
                names = getattr(cfg, field, None)
                if names is not None and tuple(names) != getattr(self.codec, field):
                    raise ValueError(f"Action order differs from world model: {field}")

        def actor_space(aid: str) -> gym.Space:
            fields = {}
            if spec.pixels:
                source = (
                    env.observation_space[aid] if self.keyed else env.observation_space
                )
                if not isinstance(source, gym.spaces.Dict) or "pixels" not in source.spaces:
                    raise ValueError(f"Actor needs a rendered POV for {aid}")
                rgb = source["pixels"]
                if rgb.dtype != np.uint8 or len(rgb.shape) != 3 or rgb.shape[-1] != 3:
                    raise ValueError("Actor pixels must be HWC uint8 RGB")
                fields["pixels"] = rgb
            if spec.state_dim:
                fields["state"] = gym.spaces.Box(
                    -np.inf, np.inf, (spec.state_dim,), np.float32
                )
            return gym.spaces.Dict(fields)

        self.observation_space = (
            gym.spaces.Dict({a: actor_space(a) for a in self.agents})
            if self.keyed
            else actor_space(self.agents[0])
        )

    def _observe(self, obs):
        def select(aid, item):
            out = {}
            if self.policy_spec.pixels:
                if not isinstance(item.get("pixels"), np.ndarray):
                    raise ValueError(f"Missing RGB observation for {aid}")
                out["pixels"] = item["pixels"]
            if self.policy_spec.state_dim:
                if item.get("state") is None:
                    raise ValueError(f"Missing state observation for {aid}")
                out["state"] = np.asarray(
                    self.project_state(aid, item["state"]), dtype=np.float32
                )
            return out

        result = (
            {a: select(a, obs[a]) for a in self.agents}
            if self.keyed
            else select(self.agents[0], obs)
        )
        if not self.observation_space.contains(result):
            raise ValueError(
                "Missing or invalid actor input; check seed, rendered POVs and state projection"
            )
        return result

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._observe(obs), info

    @staticmethod
    def _require_outcomes(info):
        if info.get("has_outcomes") is False:
            raise ValueError(
                "Policy transfer requires reward and termination predictions"
            )

    def _expand(self, action):
        disc, cont = self.codec.encode(action)
        cont[self.deltas] /= self.repeat
        first = self.codec.decode(disc, cont)
        held = disc.copy()
        held[self.taps] = 0
        return [first] + [self.codec.decode(held, cont) for _ in range(self.repeat - 1)]

    def step(self, action):
        if self.keyed:
            sequences = {a: self._expand(action[a]) for a in self.agents}
            steps = [
                {a: seq[i] for a, seq in sequences.items()} for i in range(self.repeat)
            ]
        else:
            steps = self._expand(action)
        if self._chunked:
            obs, reward, term, trunc, info = self.env.step_sequence(steps)
            self._require_outcomes(info)
            return self._observe(obs), reward, term, trunc, info

        total = {a: 0.0 for a in self.agents} if self.keyed else 0.0
        for subaction in steps:
            obs, reward, term, trunc, info = self.env.step(subaction)
            self._require_outcomes(info)
            if self.keyed:
                for aid in self.agents:
                    total[aid] += float(reward[aid])
                if term["__all__"] or trunc["__all__"]:
                    break
            else:
                total += float(reward)
                if term or trunc:
                    break
        return self._observe(obs), total, term, trunc, info
