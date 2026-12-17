"""The Gymnasium environment shared by every adapter plugin.

With `until: period` the game runs live and a step follows rtgym: `step(action)` waits for
the current period to end, returns the observation read in it (the previous action was held
there), and starts the next period, which applies `action` at once. So the delay from an
observation to the action chosen from it is one period whatever the agent's speed, as long as it
decides within the period. With `until: ready` a step is synchronous: apply the action, wait
until the game accepts input again, return what it shows. With `until: lockstep` the bridge
advances the requested simulation ticks and freezes between actions.
"""

from __future__ import annotations

import string
import threading
import warnings
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import gymnasium as gym
import numpy as np

from vidyagym.gym.clock import ElasticClock, now, sleep_until
from vidyagym.gym.contracts import BundleBinding, GameAdapter, Task
from vidyagym.gym.meter import Meter
from vidyagym.gym.timing import Timing
from vidyagym.gym.validation import (
    OrderingViolation,
    validate_action,
    validate_epoch,
    validate_events,
)
from vidyagym.schemas import (
    AdapterConfig,
    BundleSnapshot,
    CapabilitySet,
    CreationTrace,
    DetachReport,
    GameSession,
    ModAttachment,
    ModFile,
    Observed,
    Transition,
)

class UnboundedText(gym.spaces.Text):
    """Unbounded UTF-8 text observation space (no length cap, full Unicode)."""

    def __init__(self, *, min_length: int = 1, sample_max_length: int = 256) -> None:
        super().__init__(
            max_length=sample_max_length,
            min_length=min_length,
            charset=string.printable,
        )

    def contains(self, x: Any) -> bool:
        return isinstance(x, str) and len(x) >= self.min_length

    def __repr__(self) -> str:
        return f"UnboundedText(min_length={self.min_length})"


ObsMode = Literal["both", "pixels", "text", "state"]
TEXT_SPACE = UnboundedText(min_length=1)
ENV_INFO = {
    "tick",
    "t",
    "epoch",
    "action_seq",
    "events",
    "reward_terms",
    "metrics",
    "timing",
    "progress",
    "terminal_reason",
    "success",
    "truncation_reason",
    "error",
    "legal_actions",
    "action_mask",
}
class ContractViolation(RuntimeError):
    """An adapter violated an invariant required by the contract or its claims."""


def require_frames(space: gym.Space) -> None:
    """Every environment observes RGB frames: a Dict space with an HxWx3 uint8 `pixels` Box."""

    pixels = space.spaces.get("pixels") if isinstance(space, gym.spaces.Dict) else None
    if not (
        isinstance(pixels, gym.spaces.Box)
        and pixels.dtype == np.uint8
        and len(pixels.shape) == 3
        and pixels.shape[2] == 3
    ):
        raise ContractViolation(
            "observation_space must be a Dict with a 'pixels' Box of shape (H, W, 3) and "
            f"dtype uint8 (frames from the game), got {space}"
        )


def with_frame(space: gym.Space, frame: Any) -> gym.Space:
    """`space` with its `pixels` Box resized to `frame` (`'640x360'` or `(width, height)`)."""

    from vidyagym.schemas import parse_resolution

    if frame is None:
        return space
    if not isinstance(space, gym.spaces.Dict) or "pixels" not in space.spaces:
        return space
    require_frames(space)
    width, height = parse_resolution(frame)
    pixels = gym.spaces.Box(0, 255, shape=(height, width, 3), dtype=np.uint8)
    return gym.spaces.Dict({**space.spaces, "pixels": pixels})


def require_observations(space: gym.Space, task: Any) -> None:
    """Every environment observes a Dict (with optional `pixels` frames) and `text` from `task.describe`."""

    if not isinstance(space, gym.spaces.Dict):
        raise ContractViolation(f"observation_space must be a Dict, got {space}")
    if "pixels" in space.spaces:
        require_frames(space)
    for key in ("text", "actions"):
        if key in space.spaces:
            raise ContractViolation(
                f"the adapter must not provide {key!r}; VidyaEnv adds it"
            )
    if not callable(getattr(task, "describe", None)):
        raise ContractViolation(
            f"task {getattr(task, 'id', task)!r} needs describe(state) -> str, the text "
            "observation"
        )


def default_action(space: gym.Space) -> Any:
    """A valid do-nothing-ish element of `space` (zeros, clipped into the space)."""

    if isinstance(space, gym.spaces.Discrete):
        return np.int64(space.start)
    if isinstance(space, gym.spaces.Box):
        return np.clip(np.zeros(space.shape), space.low, space.high).astype(space.dtype)
    if isinstance(space, gym.spaces.MultiBinary):
        return np.zeros(space.shape, dtype=space.dtype)
    if isinstance(space, gym.spaces.MultiDiscrete):
        return np.asarray(space.start, dtype=space.dtype)
    if isinstance(space, gym.spaces.Dict):
        return {key: default_action(sub) for key, sub in space.spaces.items()}
    if isinstance(space, gym.spaces.Tuple):
        return tuple(default_action(sub) for sub in space.spaces)
    return space.sample()


class StepValidator:
    """The ordering rules every observation must follow, given the one before it.

    Epochs match the reset, the observation reports the action that was sent (not an older
    one), event seqs strictly increase, and each event falls between the previous observation
    and this one. Violations raise `ContractViolation`; `check()` advances when valid.
    """

    def __init__(self) -> None:
        self.begin(None)

    def begin(self, epoch: int | None, t: float = 0.0) -> None:
        self.epoch = epoch
        self.t = t
        self.event_seq = -1

    def check(self, t: Transition, *, expected_seq: int | None = None) -> None:
        try:
            validate_epoch(t.epoch, self.epoch)
            validate_action(t.action_seq, expected_seq)
            previous = validate_events(
                t.events,
                previous_seq=self.event_seq,
                epoch=t.epoch,
                t_start=self.t,
                t_end=t.t_end,
            )
        except OrderingViolation as exc:
            raise ContractViolation(str(exc)) from None
        if t.t_end is not None:
            self.t = t.t_end
        self.event_seq = previous


@dataclass
class _Period:
    """What one period did (filled by the period thread)."""

    action: Any = None
    seq: int | None = None
    t_act: float = 0.0
    send_control: float | None = None
    get_obs: float | None = None
    late: bool = False
    observed: Observed | None = None
    error: Exception | None = None


class VidyaEnv(gym.Env):
    """Composes one `GameAdapter` and one `Task` into a validated real-time Gymnasium
    environment (see the module docstring for the step semantics)."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        adapter: GameAdapter,
        task: Task,
        config: AdapterConfig,
        *,
        capabilities: CapabilitySet | None = None,
        timing: Timing | None = None,
        timing_sources: tuple[str, ...] = (),
        bundle: BundleBinding | None = None,
    ):
        self.adapter = adapter
        self.task = task
        self.config = config
        self._bundle = bundle
        self._scoped_attachment = False
        raw_agents = getattr(task, "agents", None) or getattr(adapter, "agents", None)
        self.agents: tuple[str, ...] = (
            tuple(str(a) for a in raw_agents) if raw_agents else ("agent_0",)
        )
        # Check if adapter already exposes agent-keyed observation/action Dict spaces.
        self._adapter_agent_obs = isinstance(adapter.observation_space, gym.spaces.Dict) and all(
            aid in adapter.observation_space.spaces for aid in self.agents
        )
        self._adapter_agent_act = isinstance(adapter.action_space, gym.spaces.Dict) and all(
            aid in adapter.action_space.spaces for aid in self.agents
        )
        if not self._adapter_agent_obs:
            require_observations(adapter.observation_space, task)
        self.timing_config = timing or Timing.from_dict(config.timing)
        self.timing_sources = timing_sources or (
            ("make",) if config.timing else ("defaults",)
        )
        self._declared_capabilities = capabilities or CapabilitySet()
        self.action_space = (
            gym.spaces.Dict({aid: adapter.action_space.spaces[aid] for aid in self.agents})
            if self._adapter_agent_act
            else gym.spaces.Dict({aid: adapter.action_space for aid in self.agents})
        )
        raw_noop = getattr(adapter, "noop_action", None)
        self._adapter_noop = raw_noop
        self._noop = (
            raw_noop
            if (raw_noop is None or self._adapter_agent_act)
            else {aid: raw_noop for aid in self.agents}
        )
        self._default = (
            self._noop
            if self._noop is not None
            else default_action(self.action_space)
        )
        self.observation_space = self._full_space()
        self.render_mode = config.render_mode

        t = self.timing_config
        self.meter = Meter(t)
        self._clock = ElasticClock(t.period, t.capture_at, t.max_overrun)
        self._validator = StepValidator()
        self._thread: threading.Thread | None = None
        self._period: _Period | None = None
        self._previous_act: float | None = None
        self._last_raw: Any = None
        self._last_observation: Any = None
        self._legal_actions: dict[str, tuple[Any, str]] | None = None
        self._action_mask: dict[str, np.ndarray] | None = None
        self._t0 = 0.0
        self._t_returned: float | None = None
        self._previous_frame: tuple[int | None, int | None] = (None, None)
        self._warned = False
        self._steps = 0
        self._done = True
        self._closed = False

    # ------------------------------------------------------------------ spaces

    def _full_space(self) -> gym.spaces.Dict:
        if self._adapter_agent_obs:
            return gym.spaces.Dict(
                {
                    aid: gym.spaces.Dict(
                        {**self.adapter.observation_space.spaces[aid].spaces, "text": TEXT_SPACE}
                    )
                    for aid in self.agents
                }
            )
        spaces = dict(self.adapter.observation_space.spaces)
        spaces["text"] = TEXT_SPACE
        base = gym.spaces.Dict(spaces)
        return gym.spaces.Dict({aid: base for aid in self.agents})

    @property
    def capabilities(self) -> CapabilitySet:
        """Live claims reported by the adapter (e.g. a bridge `hello`), else declared ones."""

        live = getattr(self.adapter, "capabilities", None)
        return live if isinstance(live, CapabilitySet) else self._declared_capabilities

    @property
    def noop_action(self) -> Any:
        """The plugin's do-nothing action, or None if it declares none."""

        return self._noop

    @property
    def active_controls(self) -> tuple[str, ...]:
        """Declared active control subset (empty means all keys in `action_space`)."""

        task_controls = getattr(self.task, "active_controls", None)
        if task_controls:
            return tuple(task_controls)
        raw = getattr(self.adapter, "active_controls", ()) or ()
        return tuple(raw)

    @property
    def action_mask(self) -> dict[str, np.ndarray] | None:
        """Current per-control `0/1` `int8` availability mask, or `None` if unmasked."""

        return self._action_mask

    # ------------------------------------------------------------------ bundle, mods & provenance

    @property
    def root(self) -> Path | None:
        """Environment package directory on disk, or `None` for built-in in-memory adapters."""

        return self._bundle.root if self._bundle is not None else None

    @property
    def game_dir(self) -> Path | None:
        """Target game installation directory, or `None` when none applies."""

        return self._bundle.game_dir if self._bundle is not None else None

    @property
    def mods(self) -> tuple[ModFile, ...]:
        """Declared or attached mod files for this environment and their live status on disk."""

        return self._bundle.mods if self._bundle is not None else ()

    @property
    def attachment(self) -> ModAttachment | None:
        """Active mod attachment receipt for this environment, or `None` when detached."""

        return self._bundle.attachment if self._bundle is not None else None

    @property
    def session(self) -> GameSession | None:
        """Live or most recent managed game process for this environment."""

        return self._bundle.session if self._bundle is not None else None

    @property
    def trace(self) -> CreationTrace | None:
        """Creation and lifecycle provenance stored at `<root>/evidence/creation_trace.json`."""

        return self._bundle.trace if self._bundle is not None else None

    def inspect(self) -> BundleSnapshot | None:
        """Complete Pydantic `BundleSnapshot` of mods, attachment, session, and creation trace."""

        return self._bundle.snapshot() if self._bundle is not None else None

    def attach(
        self,
        *,
        game_dir: str | Path | None = None,
        pip: bool = False,
        build: bool = False,
        verify: bool = False,
    ) -> ModAttachment:
        """Persistently attach this environment's mod files into the game directory."""

        if self._bundle is None:
            raise RuntimeError(
                f"environment {self.config.game!r} has no on-disk package bundle to attach"
            )
        att = self._bundle.attach(game_dir=game_dir, pip=pip, build=build, verify=verify)
        self._scoped_attachment = False
        return att

    def detach(self, *, pip: bool = False) -> DetachReport:
        """Stop any running game session, then detach mod files and restore original backups."""

        if self._bundle is None:
            raise RuntimeError(
                f"environment {self.config.game!r} has no on-disk package bundle to detach"
            )
        self._join()
        self._done = True
        self.adapter.close()
        sess = self._bundle.session
        if sess is not None and sess.alive:
            raise RuntimeError(
                f"{self.config.game}: game process (pid {sess.pid}, state {sess.state}) "
                "is still alive; refusing to detach mod files while running"
            )
        report = self._bundle.detach(pip=pip)
        self._scoped_attachment = False
        return report

    def _detach_scoped_if_safe(self) -> None:
        if not self._scoped_attachment or self._bundle is None:
            return
        sess = self._bundle.session
        if sess is not None and sess.alive:
            return
        if self._bundle.attachment is not None:
            self._bundle.detach(pip=False)
        self._scoped_attachment = False

    def encode(self, action: Any) -> Any:
        """The `action_space` action nearest a bridge action (each value becomes its nearest bin)."""

        return action

    @property
    def legal_actions(self) -> dict[str, tuple[Any, str]] | None:
        """Dynamic legal actions for the current state as `{id: (action, description)}`, or
        `None` when all actions in `action_space` are legal."""

        return self._legal_actions

    def sample_action(self) -> Any:
        """Sample one valid action for the current state.

        When the environment exposes dynamic `legal_actions`, picks uniformly from the
        current legal moves using `action_space.np_random`; else if `action_mask` (from
        `task.action_mask(obs)` or `active_controls`) is active, samples only allowed
        controls/values; otherwise delegates to `action_space.sample()`.
        """

        if self._legal_actions:
            keys = sorted(self._legal_actions)
            idx = int(self.action_space.np_random.integers(len(keys)))
            return self._legal_actions[keys[idx]][0]
        if self._action_mask is not None:
            from vidyagym.gym.input_space import sample_masked_action

            return sample_masked_action(
                self.action_space,
                action_mask=self._action_mask,
                noop=self._noop,
            )
        return self.action_space.sample()

    def _refresh_action_mask(
        self, observation: Any, *, done: bool = False
    ) -> dict[str, np.ndarray] | None:
        from vidyagym.gym.input_space import active_controls_from_mask, build_action_mask

        method = getattr(self.task, "action_mask", None)
        raw_mask = None
        if callable(method):
            raw_mask = () if done else method(observation)
        mask = build_action_mask(
            self.action_space,
            noop=self._noop,
            active_controls=self.active_controls,
            raw_mask=raw_mask,
        )
        self._action_mask = mask
        setter = getattr(self.adapter, "set_active_controls_override", None)
        if callable(setter):
            if mask is not None:
                setter(active_controls_from_mask(self.action_space, mask, noop=self._noop))
            else:
                setter(None)
        return mask

    def _refresh_legal_actions(
        self, observation: Any, *, done: bool = False
    ) -> dict[str, tuple[Any, str]] | None:
        method = getattr(self.task, "legal_actions", None)
        if not callable(method):
            self._legal_actions = None
            return None
        if done:
            self._legal_actions = {}
            return self._legal_actions
        moves = method(observation)
        self._legal_actions = {
            move: (self.encode(action), text) for move, (action, text) in moves.items()
        }
        return self._legal_actions

    # ------------------------------------------------------------------ episodes

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if self._closed:
            raise RuntimeError("reset() called after close()")
        self._join()
        self._done = True
        self._clock.wait()
        if self._bundle is not None:
            _, newly_scoped = self._bundle.ensure_built_and_attached()
            if newly_scoped:
                self._scoped_attachment = True
        task_options = self.task.reset_options(seed)
        speed = getattr(self.timing_config, "speed", 1.0)
        merged_options = {**task_options, **(options or {})}
        if speed != 1.0:
            merged_options.setdefault("speed", speed)
        try:
            result = self.adapter.reset(seed=seed, options=merged_options)
        except BaseException:
            if self._scoped_attachment:
                self.adapter.close()
                self._detach_scoped_if_safe()
            raise
        self._check_raw_observation(result.observation, "reset")
        self.task.begin(result)
        self._begin(result.observation, result.epoch, steps=0)
        info: dict[str, Any] = {
            "tick": result.tick,
            "t": 0.0,
            "epoch": result.epoch,
            "fingerprint": result.fingerprint,
            "reset": dict(result.info),
            "timing_config": self.timing_config.to_dict(),
            "timing_sources": list(self.timing_sources),
        }
        legal = self._refresh_legal_actions(self._last_observation)
        if legal is not None:
            info["legal_actions"] = legal
        mask = self._refresh_action_mask(self._last_observation)
        if mask is not None:
            info["action_mask"] = mask
        return self._last_observation, info

    def _begin(self, observation: Any, epoch: int | None, *, steps: int) -> None:
        t = self.timing_config
        self._previous_frame = (None, None)
        self.meter.begin_episode()
        self._t0 = now()
        self._validator.begin(epoch, 0.0)
        self._last_raw = observation
        self._last_observation = self._present(observation)
        self._steps = steps
        self._done = False
        self._previous_act = None
        if t.until == "period":
            self._start_period(self._adapter_noop)
        self._t_returned = now()

    def wait(self) -> None:
        """Release inputs and stop the decision clock until the next reset; the game keeps
        running (rtgym `wait`)."""

        self._join()
        self._clock.wait()
        if self._adapter_noop is not None and not self._closed:
            try:
                self.adapter.act(self._adapter_noop)
            except Exception:
                pass

    @property
    def can_snapshot(self) -> bool:
        return self.capabilities.snapshot and callable(getattr(self.adapter, "snapshot", None))

    def snapshot(self) -> dict[str, Any]:
        """Save the game and task state mid-episode; `restore()` returns to it."""

        if not self.can_snapshot:
            raise RuntimeError("adapter does not support snapshot/restore")
        if self._done:
            raise RuntimeError("snapshot() needs a running episode")
        self._join()
        token = {
            "adapter": self.adapter.snapshot(),
            "task": deepcopy(self.task),
            "steps": self._steps,
        }
        return token

    def restore(self, token: dict[str, Any]) -> Any:
        """Return to a snapshot; the episode continues from there. Returns the observation."""

        if self._closed:
            raise RuntimeError("restore() called after close()")
        self._join()
        self._clock.wait()
        result = self.adapter.restore(token["adapter"])
        self._check_raw_observation(result.observation, "restore")
        self.task = deepcopy(token["task"])
        self._begin(result.observation, result.epoch, steps=token["steps"])
        return self._last_observation

    # ------------------------------------------------------------------ stepping

    def step(self, action: Any):
        if self._done:
            raise RuntimeError("step() called before reset() or after the episode ended")
        if not self.action_space.contains(action):
            if not isinstance(action, dict) or action.keys() != set(self.agents):
                received = list(action) if isinstance(action, dict) else type(action).__name__
                raise ValueError(
                    f"action outside action_space: expected top-level agent IDs "
                    f"{list(self.agents)}, got {received}; put each action under its agent ID "
                    f"even for one player (e.g. action[{self.agents[0]!r}])"
                )
            raise ValueError(f"action outside action_space: {action!r}")
        adapter_action = (
            action
            if self._adapter_agent_act
            else action[self.agents[0]]
        )
        t_called = now()
        inference = t_called - self._t_returned if self._t_returned is not None else None
        if self.timing_config.until == "period":
            self._join()
            period = self._period
            held = period.action if period else None
        elif self.timing_config.until == "lockstep":
            period = self._lockstep_step(adapter_action)
            held = adapter_action
        else:
            period = self._ready_step(adapter_action)
            held = adapter_action
        joined = now()
        assert period is not None
        if period.error is not None:
            return self._truncate_on_error(period.error)
        observed = period.observed
        assert observed is not None
        try:
            self._check_raw_observation(observed.observation, "step")
            transition = self._transition(observed, held, period.seq)
            self._validator.check(transition, expected_seq=period.seq)
            result = self.task.evaluate(transition)
        except Exception:
            self._done = True
            self._join()
            raise
        self._steps += 1
        max_steps = getattr(self.task, "max_steps", None)
        ep_done = result.is_done
        time_limit = not ep_done and max_steps is not None and self._steps >= max_steps
        self._last_raw = observed.observation
        self._last_observation = self._present(observed.observation)
        timing = self._measure(period, observed, inference, joined - t_called, t_called)
        self._done = ep_done or time_limit
        truncated = time_limit
        rewards = result.rewards(self.agents)
        term_map = result.terminated_map(self.agents)
        success_map = result.success_map(self.agents)
        info: dict[str, Any] = {
            "agents": self.agents,
            "tick": transition.tick,
            "t": transition.t_end,
            "epoch": transition.epoch,
            "action_seq": transition.action_seq,
            "events": [event.model_dump(mode="json") for event in transition.events],
            "reward_terms": dict(result.reward_terms),
            "metrics": dict(result.metrics),
            "timing": timing,
            **transition.info,
        }
        if not timing["ok"] and self.timing_config.on_violation == "raise" and not self._done:
            self._done = truncated = True
            info["truncation_reason"] = "timing"
            info["error"] = f"timing limits broken: {', '.join(timing['violations'])}"
        if result.progress is not None:
            info["progress"] = (
                dict(result.progress) if isinstance(result.progress, dict) else float(result.progress)
            )
        if ep_done:
            info["terminal_reason"] = result.reason
            info["success"] = success_map
        if time_limit:
            info["truncation_reason"] = "time_limit"
            info["success"] = success_map
        legal = self._refresh_legal_actions(self._last_observation, done=self._done)
        if legal is not None:
            info["legal_actions"] = legal
        mask = self._refresh_action_mask(self._last_observation, done=self._done)
        if mask is not None:
            info["action_mask"] = mask
        if not self._done and self.timing_config.until == "period":
            self._start_period(adapter_action)
        elif self._done and self.timing_config.wait_on_done:
            self.wait()
        self._t_returned = now()
        trunc_map: dict[str, bool] = {aid: bool(truncated) for aid in self.agents}
        trunc_map["__all__"] = bool(truncated)
        return self._last_observation, rewards, term_map, trunc_map, info

    def _truncate_on_error(self, exc: Exception):
        self._done = True
        self._legal_actions = None
        reason = "step_timeout" if isinstance(exc, TimeoutError) else "adapter_error"
        if isinstance(exc, ContractViolation):
            raise exc
        self._t_returned = now()
        err_info = {
            "agents": self.agents,
            "tick": None,
            "t": now() - self._t0,
            "truncation_reason": reason,
            "error": f"{type(exc).__name__}: {exc}",
        }
        return (
            self._last_observation,
            {aid: 0.0 for aid in self.agents},
            {**{aid: False for aid in self.agents}, "__all__": False},
            {**{aid: True for aid in self.agents}, "__all__": True},
            err_info,
        )

    def _start_period(self, action: Any) -> None:
        self._period = _Period(action=action)
        self._thread = threading.Thread(
            target=self._run_period, args=(self._period,), name="vidyagym-period", daemon=True
        )
        self._thread.start()

    def _run_period(self, period: _Period) -> None:
        """Act at the period start, read the observation at the capture time, end with the
        period (rtgym `__send_act_get_obs_and_wait`)."""

        try:
            period.t_act = now()
            if period.action is not None:
                period.seq = self.adapter.act(period.action)
            period.send_control = now() - period.t_act
            period.late = self._clock.begin()
            sleep_until(self._capture_time())
            began = now()
            period.observed = self.adapter.observe()
            period.get_obs = now() - began
            sleep_until(self._clock.t_end)
        except Exception as exc:
            period.error = exc

    def _capture_time(self) -> float:
        """The capture deadline; with `latency_ms`, early enough that the frame is that old
        when the period ends (`obs_age` checks it)."""

        clock, target = self._clock, self.timing_config.latency_ms
        if target is None:
            return clock.t_capture
        age = (self.meter.averages.get("frame_age") or (0.0, 0.0))[0]
        return min(max(clock.t_end - (target / 1000 - age), clock.t_start), clock.t_end)

    def _lockstep_step(self, action: Any) -> _Period:
        """Lockstep: bridge stays frozen between steps and advances `ticks_per_step` ticks."""

        period = _Period(action=action)
        try:
            period.t_act = now()
            try:
                period.seq = self.adapter.act(action, ticks=self.timing_config.ticks_per_step)
            except TypeError:
                period.seq = self.adapter.act(action)
            period.send_control = now() - period.t_act
            began = now()
            period.observed = self.adapter.observe()
            period.get_obs = now() - began
        except Exception as exc:
            period.error = exc
        return period

    def _ready_step(self, action: Any) -> _Period:
        """Turn-based: act, wait at least one period, then until the game accepts input."""

        period = _Period(action=action)
        try:
            period.t_act = now()
            period.seq = self.adapter.act(action)
            period.send_control = now() - period.t_act
            sleep_until(period.t_act + self.timing_config.period)
            began = now()
            period.observed = self.adapter.observe(ready_after=period.seq)
            period.get_obs = now() - began
        except Exception as exc:
            period.error = exc
        return period

    def _join(self) -> None:
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join()
        self._thread = None

    def _transition(self, observed: Observed, held: Any, seq: int | None) -> Transition:
        events = tuple(
            event.model_copy(update={"t": None if event.t is None else event.t - self._t0})
            for event in observed.events
        )
        return Transition(
            observation=observed.observation,
            events=events,
            epoch=observed.epoch,
            t_start=self._validator.t,
            t_end=observed.t - self._t0,
            action_seq=observed.action_seq,
            action=held,
            tick=observed.tick,
            info=dict(observed.info),
        )

    def _measure(
        self,
        period: _Period,
        observed: Observed,
        inference: float | None,
        join: float,
        t_called: float,
    ) -> dict[str, Any]:
        time_step = (
            period.t_act - self._previous_act if self._previous_act is not None else None
        )
        self._previous_act = period.t_act
        frame_time = observed.t - (observed.frame_age or 0.0)
        sample = {
            "inference_duration": inference,
            "join_duration": join,
            "send_control_duration": period.send_control,
            "get_obs_duration": period.get_obs,
            "time_step_duration": time_step,
            "frame_age": observed.frame_age,
            "frame_interval": observed.frame_interval,
            "distinct_frames": self._distinct_frames(observed),
            "obs_age": now() - frame_time,
            "step_duration": now() - t_called,
            "late": period.late,
        }
        timing = self.meter.record(sample)
        # Optional breakdown, not required trace fields for older/non-bridge adapters.
        for key in ("observe_rpc_duration", "capture_duration"):
            duration = getattr(observed, key, None)
            if duration is not None:
                timing[key] = duration
        if not timing["ok"] and self.timing_config.on_violation == "warn" and not self._warned:
            warnings.warn(
                f"timing limits broken: {', '.join(timing['violations'])}", stacklevel=3
            )
            self._warned = True
        return timing

    def _distinct_frames(self, observed: Observed) -> int | None:
        """New frames since the previous step: the game's frame counter if it reports one,
        else whether the frame changed (0 or 1)."""

        from vidyagym.gym.traces.format import first_pixels

        pixels = first_pixels(observed.observation)
        digest = hash(pixels.tobytes()) if isinstance(pixels, np.ndarray) else None
        count, previous = self._previous_frame
        self._previous_frame = (observed.frames, digest)
        if observed.frames is not None and count is not None:
            return observed.frames - count
        if digest is None or previous is None:
            return None
        return int(digest != previous)

    def timing(self) -> Any:
        """rtgym-style benchmarks: `(average, deviation)` per measurement and the limits
        verdict, or every step's measurements with `benchmark="trace"`."""

        if self.timing_config.benchmark == "trace":
            return {"summary": self.meter.summary(), "trace": list(self.meter.trace)}
        return self.meter.summary()

    def probe_latency(self, timeout: float = 2.0) -> float | None:
        """Measure action-to-effect time with the plugin's `probe_action`; also reported as
        `latency` in later steps. Run it between episodes: it moves the game."""

        from vidyagym.gym.probe import probe_latency

        self._join()
        latency = probe_latency(self.adapter, timeout=timeout)
        self.meter.latency = latency
        return latency

    # ------------------------------------------------------------------ observations

    def render(self):
        from vidyagym.gym.traces.format import first_pixels

        frame = first_pixels(self._last_raw)
        if isinstance(frame, np.ndarray):
            return frame
        return None

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._done = True
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5)
        try:
            self.adapter.close()
        finally:
            self._detach_scoped_if_safe()

    def _present(self, observation: dict[str, Any]) -> dict[str, Any]:
        per_agent = (
            observation
            if self._adapter_agent_obs
            else {aid: observation for aid in self.agents}
        )
        state_arg = (
            {aid: per_agent[aid].get("state") for aid in self.agents}
            if self._adapter_agent_obs
            else observation.get("state")
        )
        raw_desc = self.task.describe(state_arg)
        out: dict[str, Any] = {}
        for aid in self.agents:
            if isinstance(raw_desc, dict) and aid in raw_desc:
                txt = self._validate_text(raw_desc[aid])
            else:
                txt = self._validate_text(raw_desc)
            out[aid] = {**per_agent[aid], "text": txt}
        return out

    def _validate_text(self, text: Any) -> str:
        if not isinstance(text, str) or text not in TEXT_SPACE:
            raise ContractViolation(
                f"describe() must return a non-empty string, got {text!r:.80}"
            )
        return text

    def _text(self, state: Any) -> str:
        return self._validate_text(self.task.describe(state))

    def _check_raw_observation(self, observation: Any, where: str) -> None:
        if not self.adapter.observation_space.contains(observation):
            raise ContractViolation(
                f"{where} observation is outside the adapter observation_space"
            )
