"""Lazy model construction keeps optional training dependencies out of recording."""

from .data import VidyaDataset


def world_model(architecture: str, dataset: VidyaDataset, codec=None, *, condition_state=False, **options):
    """Build a world model from the recorded controls and observation layout."""
    from .train.wm import world_model as build

    return build(architecture, dataset, codec, condition_state=condition_state, **options)
