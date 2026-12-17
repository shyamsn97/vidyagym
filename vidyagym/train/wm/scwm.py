"""Composition and training boundaries for a state-centric multiplayer world model."""

import torch
from torch import nn

from .shared_flow import SharedStateFlow, TransitionOutcomes
from .state_renderer import view_conditions


def _slice(columns, start=None, end=None):
    return {k: x[:, start:end] for k, x in columns.items()}


def _append(history, suffix):
    return {k: torch.cat([x, suffix[k]], 1) for k, x in history.items()}


class StateCentricWorldModel(nn.Module):
    """One shared state path, optional outcomes and independently requested cameras.

    Dynamics: forward(records, controls) -> hidden, sample(hidden, records, noise,
    steps) -> next values, loss(hidden, records, targets, valid) -> scalar losses.
    Outcomes: predict(hidden, before, after) and loss(..., batch, valid).
    Renderer: loss(z, conditions) and rollout(prompt, conditions, noise, steps).
    Decoder: callable on [batch * cameras, time, tokens, channels].
    """

    def __init__(
        self,
        config,
        *,
        dynamics=None,
        outcomes=None,
        renderer=None,
        condition=view_conditions,
        decoder=None,
    ):
        super().__init__()
        self.config = config
        self.dynamics = dynamics if dynamics is not None else SharedStateFlow(config)
        if outcomes is None and config.predict_outcomes:
            outcomes = TransitionOutcomes(config)
        self.outcomes = outcomes
        self.condition = condition
        self.renderer = renderer
        self.decoder = decoder
        self.fields = {"state": "present"}
        if config.entity_dim:
            self.fields["entities"] = "entity_exists"

    def _records(self, batch):
        return {k: batch[k] for pair in self.fields.items() for k in pair}

    @staticmethod
    def _controls(batch):
        return {k: batch[k] for k in ("dt", "disc", "cont", "eligible") if k in batch}

    def _owners(self, views):
        if self.renderer is None:
            raise ValueError("Attach a renderer to request video")
        if (
            not views
            or len(set(views)) != len(views)
            or any(not 0 <= i < len(self.config.view_owners) for i in views)
        ):
            raise ValueError("Expected distinct configured view indices")
        return [self.config.view_owners[i] for i in views]

    @torch.no_grad()
    def rollout(
        self,
        prefix,
        controls,
        noise,
        *,
        steps=4,
        use_cache=False,
        views=(),
        view_noise=None,
        video_steps=4,
        view_renoise=None,
    ):
        """P observed boundaries, P-1+H controls and H explicit per-record noise draws.

        Return only the H generated boundaries and aligned transition outcomes.
        Slot membership is held fixed after the prompt. Supply a new prefix on reset.
        View noise is indexed by configured camera ID, not request order.
        use_cache requires dynamics supporting the SharedStateFlow cache protocol.
        Sliding windows must recompute history to remove all evicted information.
        """
        observed = self._records(prefix)
        history = observed
        if "valid" in controls and not controls["valid"].all():
            raise ValueError("Rollout controls must not contain gaps or padding")
        controls = self._controls(controls)
        b, p, a, _ = history["state"].shape
        h = noise["state"].size(1)
        length = p - 1 + h
        if use_cache and length > self.config.context:
            raise ValueError("Cached rollout must fit the model context")
        cache = {} if use_cache else None
        if not p or not h or a != self.config.n_agents or steps < 1:
            raise ValueError(
                "Expected nonempty prefix, horizon, configured roster and positive steps"
            )
        if any(x.shape[:2] != (b, p) for x in history.values()) or any(
            x.shape[:2] != (b, length) for x in controls.values()
        ):
            raise ValueError("Align P observations with P-1 past and H future controls")
        dt = controls["dt"]
        if not (torch.isfinite(dt) & (dt > 0)).all():
            raise ValueError("Expected positive finite elapsed time")
        if "valid" in prefix and not prefix["valid"][:, : p - 1].all():
            raise ValueError("A prefix cannot contain padded transitions")
        draws = {k: noise[k] for k in self.fields}
        if any(x.shape[:2] != (b, h) for x in draws.values()):
            raise ValueError("Provide all state and entity noise for the same horizon")
        rewards, ends, generated = [], [], []
        for i in range(h):
            stop = p + i
            start = max(0, stop - self.config.context)
            history = _slice(history, -self.config.context)
            if use_cache:
                first = 0 if i == 0 else stop - 1
                hidden = self.dynamics(history, _slice(controls, first, stop), cache=cache)
            else:
                hidden = self.dynamics(history, _slice(controls, start, stop))
            last = _slice(hidden, -1)
            before = _slice(history, -1)
            update = self.dynamics.sample(last, before, _slice(draws, i, i + 1), steps)
            after = {**before, **update}
            if self.outcomes is not None:
                reward, end = self.outcomes.predict(last, before, after)
                rewards.append(reward)
                ends.append(end)
            generated.append(after)
            history = after if use_cache else _append(history, after)

        result = {k: torch.cat([row[k] for row in generated], 1) for k in observed}
        if rewards:
            result.update(
                reward=torch.cat(rewards, 1), termination_prob=torch.cat(ends, 1)
            )
        if views:
            owners = self._owners(views)
            history = _append(observed, result)
            v = len(self.config.view_owners)
            if "z" not in prefix or prefix["z"].shape[:3] != (b, p, v):
                raise ValueError(
                    "Supply synchronized visual prompts for the configured cameras"
                )
            if view_noise is None or view_noise.shape[:3] != (b, h, v):
                raise ValueError(
                    "Expected visual noise [batch,horizon,configured views,tokens,channels]"
                )
            if not history["present"][:, :, owners].all() or (
                "view_known" in prefix
                and not prefix["view_known"][:, :, list(views)].all()
            ):
                raise ValueError(
                    "A requested camera has no continuous prompt; re-seed it"
                )
            cond = self.condition(history, owners).flatten(0, 1)

            def select(x):
                return x[:, :, list(views)].transpose(1, 2).flatten(0, 1).float()

            extra = {}
            if view_renoise is not None:
                if view_renoise.shape[:4] != (b, h, v, video_steps - 1):
                    raise ValueError(
                        "Expected intermediate draws for each configured camera"
                    )
                extra["renoise"] = select(view_renoise)
            z = self.renderer.rollout(
                select(prefix["z"]), cond, select(view_noise), video_steps, **extra
            )
            result["z"] = z.unflatten(0, (b, len(views))).transpose(1, 2)
            if self.decoder is not None:
                result["rgb"] = (
                    self.decoder(z).unflatten(0, (b, len(views))).transpose(1, 2)
                )
        return result

    def training_step(self, batch, *, self_force=0, steps=4):
        """Supervise states/outcomes only. Optionally replace the last N inputs
        with detached autoregressive samples, keeping labels at their original ticks.
        """
        records = self._records(batch)
        controls = self._controls(batch)
        valid = batch["valid"]
        t = valid.size(1)
        if not 0 <= self_force < t or (valid[:, 1:] & ~valid[:, :-1]).any():
            raise ValueError(
                "Expected a real seed, contiguous transitions and right padding only"
            )
        controls["dt"] = controls["dt"].masked_fill(~valid, 1 / self.config.video_fps)
        before, after = _slice(records, end=-1), _slice(records, 1)
        if self_force:
            p = t - self_force
            seed = _slice(before, end=p)
            noise = {k: torch.randn_like(before[k][:, p:]) for k in self.fields}
            generated = self.rollout(seed, _slice(controls, end=-1), noise, steps=steps)
            for key, flag in self.fields.items():
                if (
                    (before[flag][:, p:] != generated[flag]) & valid[:, p:, None]
                ).any():
                    raise ValueError("Self-forced suffix requires fixed membership")
                before[key] = torch.cat([seed[key], generated[key]], 1)
        hidden = self.dynamics(before, controls)
        losses = self.dynamics.loss(hidden, before, after, valid)
        if self.outcomes is not None:
            losses.update(self.outcomes.loss(hidden, before, after, batch, valid))
        return sum(losses.values()), {k: v.detach() for k, v in losses.items()}

    def renderer_batch(
        self, batch, *, views=None, prompt_length=None, state_noise=None, steps=4
    ):
        """Flatten complete cameras into examples. For DMD, read RGB latents
        only through prompt_length, with a separate full state conditioning path.

        Pass state_noise with a prefix-only batch and scheduled controls to
        replace recorded conditioning with a detached dynamics rollout.
        """
        if views is None:
            views = list(range(len(self.config.view_owners)))
        owners = self._owners(views)
        records = self._records(batch)
        if state_noise is not None:
            if prompt_length != records["state"].size(1):
                raise ValueError(
                    "For generated conditioning supply only the state prefix"
                )
            suffix = self.rollout(records, batch, state_noise, steps=steps)
            records = _append(records, suffix)
        t = records["state"].size(1)
        p = t if prompt_length is None else prompt_length
        if not 1 <= p <= t or batch["z"].size(1) < p:
            raise ValueError("Expected a nonempty synchronized visual prompt")
        keep = records["present"][:, :, owners].all(1)
        if "valid" in batch:
            keep = keep & batch["valid"].all(1, keepdim=True)
        if "view_known" in batch:
            keep = keep & batch["view_known"][:, :p, list(views)].all(1)
        if not keep.any():
            raise ValueError("No complete camera sequence in this batch")
        z = batch["z"][:, :p, list(views)].transpose(1, 2)
        return z[keep].float(), self.condition(records, owners)[keep]
