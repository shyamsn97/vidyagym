"""CPU-only checks on synthetic frozen-codec grids; no weights or game required."""

import pytest
import torch

from vidyagym.train.wm.views import JointViews


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        yield JointViews(frame_hw=(64, 128), dim=64, heads=4)


def test_permuting_cameras_preserves_owner_features_and_reorders_predictions(model):
    z = torch.randn(2, 3, 4, 8, 64)
    context = torch.randn(2, 3, 4, 64)
    owners = torch.tensor([1, 0, 1, 1])
    known = torch.rand(2, 3, 4) > 0.3
    order = torch.tensor([2, 3, 1, 0])
    torch.testing.assert_close(
        model.encode(z[:, :, order], owners[order], known[:, :, order], 2),
        model.encode(z, owners, known, 2),
    )
    torch.testing.assert_close(
        model.predict(z[:, :, order], context[:, :, order]),
        model.predict(z, context)[:, :, order],
    )


def test_shared_weights_and_masked_owner_means(model):
    z = torch.randn(1, 3, 3, 8, 64)
    owners = torch.tensor([0, 1, 0])
    known = torch.tensor([[[True, True, True], [False, True, True], [False] * 3]])
    pooled = model.encode(z, owners, known, 3)
    assert pooled.shape == (1, 3, 3, 64)
    # Process each camera in isolation, always as the first view of slot zero.
    solo = [
        model.encode(view, torch.tensor([0]), torch.ones_like(known[..., :1]), 1)
        for view in z.split(1, dim=2)
    ]
    expected = torch.zeros_like(pooled)
    expected[:, 0, 0] = (solo[0][:, 0, 0] + solo[2][:, 0, 0]) / 2
    expected[:, 1, 0] = solo[2][:, 1, 0]
    expected[:, :2, 1] = solo[1][:, :2, 0]
    torch.testing.assert_close(pooled, expected)


def test_missing_nan_views_do_not_affect_features_or_gradients(model):
    z = torch.randn(1, 2, 2, 8, 64)
    known = torch.tensor([[[True, False], [False, False]]])
    owners = torch.tensor([0, 0])
    expected = model.encode(z, owners, known, 1)
    z[~known] = torch.nan
    actual = model.encode(z.requires_grad_(), owners, known, 1)
    torch.testing.assert_close(actual, expected)
    assert actual[:, 1].count_nonzero() == 0
    actual.square().sum().backward()
    assert z.grad[~known].count_nonzero() == 0
    assert z.grad[known].abs().sum() > 0
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )


def test_no_time_or_cross_view_leakage(model):
    z = torch.randn(2, 3, 2, 8, 64)
    context = torch.randn(2, 3, 2, 64)
    owners = torch.tensor([0, 1])
    known = torch.ones(2, 3, 2, dtype=torch.bool)
    features = model.encode(z, owners, known, 2)
    predictions = model.predict(z, context)
    for tick in range(3):
        step = slice(tick, tick + 1)
        torch.testing.assert_close(
            features[:, step], model.encode(z[:, step], owners, known[:, step], 2)
        )
        for camera in range(2):
            view = slice(camera, camera + 1)
            torch.testing.assert_close(
                predictions[:, step, view],
                model.predict(z[:, step, view], context[:, step, view]),
            )


@pytest.mark.parametrize("dim", [64, 128])
def test_near_persistence_with_first_step_gradients(dim):
    model = JointViews(frame_hw=(64, 128), dim=dim, heads=4)
    z = torch.randn(1, 2, 1, 8, 64, requires_grad=True)
    context = model.encode(
        z, torch.tensor([0]), torch.ones(1, 2, 1, dtype=torch.bool), 1
    )
    context.retain_grad()
    pred = model.predict(z, context)
    assert pred.shape == z.shape
    assert 0 < (pred - z).square().mean().sqrt() < 0.03
    pred.square().mean().backward()
    assert z.grad.abs().sum() > 0
    assert context.grad.abs().sum() > 0
    assert model.queries.grad.shape == (4, dim)
    assert (model.queries.grad.abs().sum(dim=-1) > 0).all()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name
