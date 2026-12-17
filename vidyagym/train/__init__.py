"""Lightweight pure-PyTorch BC + PPO training for 1-agent and N-agent VidyaGym environments."""

from vidyagym.train.bc import collect_teacher_demos, train_bc
from vidyagym.train.dataset import TraceDataset, Transition
from vidyagym.train.policy import ActionCodec, VidyaPolicy, load_checkpoint_policy
from vidyagym.train.ppo import evaluate_policy, train_ppo, train_smoke
from vidyagym.train.transfer import DecisionEnv, PolicySpec

__all__ = [
    "ActionCodec",
    "DecisionEnv",
    "PolicySpec",
    "TraceDataset",
    "Transition",
    "VidyaPolicy",
    "collect_teacher_demos",
    "evaluate_policy",
    "load_checkpoint_policy",
    "train_bc",
    "train_ppo",
    "train_smoke",
]
