"""Named projection of recorded controls and its inverse for live Gym actions."""

from dataclasses import asdict, dataclass

import gymnasium as gym
import numpy as np

from vidyagym.gym.input_space import STANDARD_NOOP_ACTION


@dataclass(frozen=True)
class ActionSpec:
    buttons: tuple[str, ...]
    axes: tuple[str, ...]
    scales: tuple[float, ...]

    def __post_init__(self):
        names = self.buttons + self.axes
        if not self.buttons or len(set(names)) != len(names):
            raise ValueError("Expected unique control names")
        if (
            len(self.axes) != 2
            or len(self.scales) != 2
            or not all(np.isfinite(s) and s > 0 for s in self.scales)
        ):
            raise ValueError("Expected two positive angle scales")

    def config(self):
        return {k: list(v) for k, v in asdict(self).items()}

    def targets(self, info, disc, cont):
        def select(names, values, active):
            if len(names) != len(set(names)) or values.shape[1] != len(names):
                raise ValueError("Duplicate names or mismatched recording shape")
            if not np.isfinite(values).all():
                raise ValueError("Non-finite recorded controls")
            for i, name in enumerate(names):
                if name not in active and not np.allclose(values[:, i], STANDARD_NOOP_ACTION[name]):
                    raise ValueError(f"Unexpected non-neutral channel: {name}")
            return values[:, [names.index(name) for name in active]].astype(np.float32)

        if not np.isin(disc, [0, 1]).all():
            raise ValueError("Expected binary held controls")
        return (select(info["disc_names"], disc, self.buttons), select(info["cont_names"], cont, self.axes))

    def decode(self, held, degrees, space, noop):
        action = {
            key: np.asarray(value, dtype=space[key].dtype)
            if isinstance(space[key], gym.spaces.Box)
            else value
            for key, value in noop.items()
        }
        action.update({k: int(v) for k, v in zip(self.buttons, held, strict=True)})
        for key, value in zip(self.axes, degrees, strict=True):
            box = space[key]
            if not isinstance(box, gym.spaces.Box) or box.shape != ():
                raise ValueError(f"Expected a continuous scalar for {key}")
            action[key] = np.asarray(np.clip(value, box.low, box.high), dtype=box.dtype)
        if not space.contains(action):
            raise ValueError("Decoded controls outside the Gym action space")
        return action
