"""Offline and streaming views of the same left-padded causal window."""

from collections import deque

import torch


def windows(x, k):
    if k < 1 or not len(x):
        raise ValueError("Need positive history and a non-empty clip")
    padded = torch.cat([x[:1].expand(k - 1, -1), x])
    return padded.unfold(0, k, 1).transpose(1, 2).contiguous()


class History:
    def __init__(self, k):
        if k < 1:
            raise ValueError("Need positive history")
        self.frames = deque(maxlen=k)

    def reset(self):
        self.frames.clear()

    def push(self, frame):
        if not self.frames:
            self.frames.extend([frame] * self.frames.maxlen)
        else:
            self.frames.append(frame)
        return torch.stack(tuple(self.frames), dim=1)
