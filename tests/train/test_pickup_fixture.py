"""Offline checks of pickup ground truth; no world model or game required."""

import pytest
import torch

from examples.joint_pickup import PickupWindows, counterfactual_metrics, observe


def _starts(ds):
    state = ds.data["state"][:: ds.branches, 0, :, :2].flatten(1)
    item = ds.data["entities"][:: ds.branches, 0, 0, :2]
    return set(map(tuple, torch.cat((item, state), dim=1).tolist()))


@pytest.mark.parametrize("agents", [2, 4])
def test_grouped_splits_and_matched_branches(agents):
    val = PickupWindows(agents=agents, seed=42, split="val")
    same = PickupWindows(agents=agents, seed=42, split="val")
    train = PickupWindows(agents=agents, seed=42)
    assert _starts(val).isdisjoint(_starts(train))
    assert _starts(val) != _starts(PickupWindows(agents=agents, seed=43, split="val"))
    for key, value in val.data.items():
        assert torch.equal(value, same.data[key])

    n = 2**agents
    assert len(val) == val.families * n
    disc = val.data["disc"][:, 0]
    for fixed in (val.data["state"][:, 0], val.data["entities"][:, 0], disc[..., 0]):
        assert torch.equal(fixed, fixed[::n].repeat_interleave(n, dim=0))
    masks = (disc[..., 1] * (2 ** torch.arange(agents))).sum(-1)
    assert torch.equal(masks, torch.arange(n).repeat(val.families))

    # Every all-reachable start offers the A/B counterfactual; priorities
    # must be balanced even when everyone tries to take at once.
    winners = val.data["claim_target"][:, 0, 0].reshape(-1, n)
    singles = winners[:, 2 ** torch.arange(agents)]
    contest = (singles == torch.arange(1, agents + 1)).all(-1)
    assert contest.sum() >= 100
    assert torch.equal(winners[contest, :3], torch.arange(3).expand(int(contest.sum()), 3))
    counts = torch.bincount(winners[contest, -1], minlength=agents + 1)
    assert (counts[1:] == contest.sum() // agents).all()
    assert (singles == 0).any()


@pytest.mark.parametrize("agents", [2, 4])
def test_one_tick_post_move_priority_and_observations(agents):
    ds = PickupWindows(agents=agents, split="val")
    row = ds[0]
    assert {k: tuple(v.shape) for k, v in row.items()} == {
        "state": (2, agents, 4),
        "entities": (2, 1, 3),
        "disc": (1, agents, 2),
        "cont": (1, agents, 0),
        "dt": (1,),
        "reward": (1, agents),
        "valid": (1,),
        "terminated": (1,),
        "truncated": (1,),
        "claim_target": (1, 1),
    }
    for name in ("state", "entities", "cont", "dt", "reward"):
        assert row[name].dtype == torch.float32
    for name in ("terminated", "truncated", "valid"):
        assert row[name].dtype == torch.bool
    assert row["claim_target"].dtype == row["disc"].dtype == torch.long
    data = ds.data
    assert data["valid"].all() and not data["truncated"].any()
    assert (data["dt"] == 0.125).all()
    start, end = data["state"].unbind(1)
    item, final = data["entities"][:, :, 0].unbind(1)
    assert (item[:, 2] == 1).all() and (start[..., 3] == 0).all()
    assert torch.equal(final[:, :2], item[:, :2])
    move, take = data["disc"][:, 0].unbind(-1)
    x, y, rank, _ = start.unbind(-1)
    assert (rank.sort().values == torch.arange(agents)).all()
    assert torch.equal(rank, end[..., 2])
    dx = (move == 2).long() - (move == 4).long()
    dy = (move == 3).long() - (move == 1).long()
    raw = torch.stack((x + dx, y + dy), dim=-1)
    assert (raw != raw.clamp(0, 4)).any()
    assert torch.equal(end[..., :2], raw.clamp(0, 4))
    on_item = (end[..., :2] == item[:, None, :2]).all(-1)
    far = (start[..., :2] - item[:, None, :2]).abs().sum(-1) > 1
    assert (far & take.bool()).any()
    eligible = on_item & take.bool()
    # A runner wins iff eligible and no eligible competitor outranks it.
    better = rank[:, None, :] < rank[:, :, None]
    won = eligible & ~(better & eligible[:, None, :]).any(-1)
    assert torch.equal(data["reward"][:, 0], won.float())
    assert torch.equal(end[..., 3], won.float())
    assert (final[:, 2] + end[..., 3].sum(-1) == 1).all()
    assert torch.equal(data["terminated"][:, 0], won.any(-1))
    assert torch.equal(data["claim_target"][:, 0, 0], (won * torch.arange(1, agents + 1)).sum(-1))
    for viewer in range(agents):
        visible = observe(end, viewer)
        assert torch.equal(visible[..., :3], end[..., :3])
        assert torch.equal(visible[..., 3].sum(-1), won[:, viewer].float())
        changed = end.clone()
        changed[:, (viewer + 1) % agents, 3] += 1
        assert torch.equal(observe(changed, viewer), visible)


@pytest.mark.parametrize("agents", [2, 4])
def test_timeout_or_claim_with_invalid_suffix(agents):
    data = PickupWindows(agents=agents, length=16, split="val").data
    claim = data["terminated"][:, 0]
    assert claim.any() and (~claim).any()
    assert data["valid"][:, 0].all()
    assert not data["valid"][claim, 1:].any()
    assert data["valid"][~claim].all()
    assert not data["truncated"][:, :-1].any()
    assert torch.equal(data["truncated"][:, -1], ~claim)
    assert torch.equal(data["dt"], data["valid"].float() / 8)
    for key in ("reward", "claim_target", "disc", "terminated"):
        assert not data[key][:, 1:].any()
    for key in ("state", "entities"):
        assert (data[key][:, 1:] == data[key][:, 1:2]).all()


def test_changed_pairs_require_both_correct_and_exclude_unchanged():
    target = torch.tensor([0, 1, 2, 2, 0, 1, 2, 1])
    # Wrong baseline on the first pair; last pair is unchanged and unscored.
    claim = torch.tensor([1, 1, 2, 2, 0, 0, 2, 0])
    assert counterfactual_metrics(claim, target) == {
        "counterfactual_pairs": 3,
        "counterfactual_accuracy": pytest.approx(2 / 3),
    }
    none = torch.zeros(4, dtype=torch.long)
    assert counterfactual_metrics(none, none)["counterfactual_accuracy"] is None
