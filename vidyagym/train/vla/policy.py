"""Streaming, single-player action adapter. No teacher, cache or game-state inputs."""

from time import perf_counter

import torch

from .history import History


class PixelPolicy:
    def __init__(self, encoder, heads, spec, config, action_space, noop_action, *, profile=False):
        manifest = config["manifest"]
        if (
            manifest["encoder"] != encoder.config
            or manifest["weights"] != encoder.fingerprint()
            or manifest["actions"] != spec.config()
        ):
            raise ValueError("Adapter and runtime encoder or controls do not match")
        self.encoder, self.heads, self.spec = encoder, heads.eval(), spec
        self.history = History(config["history"])
        self.space, self.noop = action_space, noop_action
        self.profile = profile
        self.timings = []

    def reset(self, obs=None, info=None):
        self.history.reset()
        self.timings.clear()

    def _clock(self):
        if not self.profile:
            return
        device = self.encoder.device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()
        return perf_counter()

    @torch.no_grad()
    def act(self, obs, info=None):
        start = self._clock()
        pixels = self.encoder.prepare(obs["agent_0"]["pixels"][None])
        prepared = self._clock()
        vector = self.encoder.forward(pixels)
        encoded = self._clock()
        held, look = self.heads.predict(self.history.push(vector))
        controls = self.spec.decode(
            held[0].cpu().numpy(), look[0].cpu().numpy(), self.space["agent_0"], self.noop["agent_0"]
        )
        action = {"agent_0": controls}
        if not self.space.contains(action):
            raise ValueError("Incompatible agent action space")
        if self.profile:
            end = self._clock()
            self.timings.append((prepared - start, encoded - prepared, end - encoded, end - start))
        return action
