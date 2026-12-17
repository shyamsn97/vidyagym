import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("PIL")

from examples.ror2.evaluate_pose import baselines, heading, score_fork  # noqa: E402
from examples.ror2.train_pose import BUTTONS, Episode, windows, yaw_correlations  # noqa: E402
from vidyagym.train.wm.pose_flow import (  # noqa: E402
    PoseConfig,
    PoseFlow,
    apply_delta,
    pose_delta,
    pose_from_look,
)


def test_pose_wrap_and_local_translation():
    first = torch.tensor([[2.0, 1.0, 3.0, 3.13, -0.2]])
    second = torch.tensor([[3.0, 4.0, 5.0, -3.13, 0.1]])
    delta = pose_delta(first, second)
    assert 0 < delta[0, 3] < 0.03
    torch.testing.assert_close(apply_delta(first, delta), second)
    with pytest.raises(ValueError, match="look"):
        pose_from_look(first[:, :3], torch.zeros(1, 3))


def test_clean_context_and_rollout_are_causal():
    torch.manual_seed(90)
    model = PoseFlow(PoseConfig(3, width=16, depth=1, heads=2, context=6))
    p, a, dt = torch.randn(2, 7, 5), torch.randn(2, 6, 3), torch.full((2, 6), 0.125)
    loss = model.loss(p, a, dt)
    loss.backward()
    assert all(
        param.grad is not None and param.grad.isfinite().all()
        for param in model.parameters()
    )
    model.eval()
    alt = a.clone()
    alt[:, 4:] = 100
    with torch.no_grad():
        poses = p[:, :-1].clone()
        poses[:, 4:] = -300
        h = model.encode(p[:, :-1], a, dt)
        torch.testing.assert_close(h[:, :4], model.encode(poses, alt, dt)[:, :4])
    noise = torch.randn(2, 4, 5)
    path = model.rollout(p[:, :3], a, dt, noise, 3)
    other = model.rollout(p[:, :3], alt, dt, noise, 3)
    torch.testing.assert_close(path[:, :2], other[:, :2])
    assert not torch.allclose(path[:, 2:], other[:, 2:])
    with pytest.raises(ValueError, match="horizon"):
        model.rollout(p[:, :3], a, dt, noise[:, :-1], 3)


def test_hybrid_uses_pending_commands_and_preserves_learned_motion():
    model = PoseFlow(PoseConfig(1, width=16, depth=1, heads=2, context=4)).eval()
    prompt = torch.zeros(1, 3, 5)
    actions = torch.tensor([0.2, -0.1, 0.0, 0.4, 0.5]).view(1, 5, 1)
    dt = torch.full((1, 5), 0.125)
    noise = torch.ones(1, 3, 5)
    learned = model.rollout(prompt, actions, dt, noise, 2)
    hybrid = model.rollout(prompt, actions, dt, noise, 2, integrate_yaw_index=0)
    torch.testing.assert_close(hybrid[0, :, 3], torch.tensor([0.2, 0.1, 0.1]))
    torch.testing.assert_close(hybrid[0, 0, :3], learned[0, 0, :3])
    assert not torch.allclose(hybrid[0, 1, :3], learned[0, 1, :3])


def test_windows_do_not_cross_resets_and_lag_is_causal():
    actions = torch.zeros(12, len(BUTTONS) + 2)
    actions[:, -2] = torch.tensor(
        [0.0, 0.2, -0.1, 0.0, 0.1, 0.4, 0.0, 0.1, -0.2, 0.0, 0.0, 0.0]
    )
    poses = torch.zeros(13, 5)
    poses[3:, 3] = actions[:-2, -2].cumsum(0)
    episodes = {0: Episode(poses, actions), 1: Episode(poses + 1, actions)}
    windows_p, windows_a = windows(episodes, 5)
    assert windows_p.shape == (16, 6, 5)
    assert windows_a.shape == (16, 5, len(BUTTONS) + 2)
    assert not windows_p[:, :, 0].diff(dim=1).any()
    corr = yaw_correlations(episodes)
    assert corr.index(max(corr)) == 2


def test_gate_requires_motion_and_straight_control_not_just_turns():
    actions = torch.zeros(3, 34, len(BUTTONS) + 2)
    actions[0, 2:10, -2] = -torch.pi / 20
    actions[1, 2:10, -2] = torch.pi / 20
    predicted = baselines(torch.zeros(3, 3, 5), actions, 2)["delayed"]
    torch.testing.assert_close(
        heading(predicted)[:, -1], torch.tensor([-72.0, 72.0, 0.0])
    )
    truth = predicted[:2].clone()
    truth[:, -1, 0] = torch.tensor([-2.0, 2.0])
    assert not score_fork(predicted, truth)["passed"]
    predicted[:2] = truth
    assert score_fork(predicted, truth)["passed"]
    predicted[2, -1, 3] = 0.3
    assert not score_fork(predicted, truth)["passed"]
