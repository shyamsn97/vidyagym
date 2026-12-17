"""The entire trainable part of the policy. Angles are in degrees at the decode boundary."""

import torch
from torch import nn


def readout(width, outputs):
    return nn.Sequential(
        nn.Flatten(1),
        nn.LayerNorm(width, elementwise_affine=False),
        nn.Linear(width, 256),
        nn.GELU(),
        nn.Linear(256, outputs),
    )


class ActionHeads(nn.Module):
    def __init__(self, width, history, spec):
        super().__init__()
        self.buttons = readout(width * history, len(spec.buttons))
        self.look = readout(width * history, len(spec.axes))
        self.register_buffer("scales", torch.tensor(spec.scales, dtype=torch.float32), persistent=False)
        self.register_buffer("center", torch.zeros(width))

    def forward(self, x):
        x = x - self.center
        return self.buttons(x), self.look(x)

    @torch.no_grad()
    def predict(self, x):
        logits, look = self(x)
        return logits >= 0, look * self.scales
