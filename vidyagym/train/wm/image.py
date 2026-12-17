"""Common single-view, one-latent-per-observation model contract."""

from vidyagym.data.dataset import VidyaDataset
from vidyagym.train.wm.codecs import ImageCodec
from vidyagym.train.wm.core import BaseWorldModel


class ImageWorldModel(BaseWorldModel):
    def __init__(self, config, codec: ImageCodec | None = None):
        super().__init__(config)
        self.codec = ImageCodec.bind(config, codec)

    def train(self, mode=True):
        super().train(mode)
        if self.codec is not None:
            self.codec.eval()
        return self

    def fit(self, dataset: VidyaDataset, *, cache, steps, length=8, batch_size=1,
            device="cpu", lr=3e-4, max_seconds=None):
        """Train from the same RGB dataset as BC, with reset-inclusive latents."""
        from pathlib import Path
        from .codecs import precompute_latents
        from .pipeline import TransitionWindows, WorldModelTrainer

        if self.codec is None or dataset.split not in (None, "train"):
            raise ValueError("Expected a training dataset and an image codec")
        if Path(cache).resolve().is_relative_to(dataset.root.resolve()):
            raise ValueError("Store latent caches outside the dataset")
        if (list(self.config.disc_names) != dataset.info["disc_names"]
                or list(self.config.cont_names) != dataset.info["cont_names"]):
            raise ValueError("Action layout differs from the world model")
        train = VidyaDataset(dataset.root, split="train")
        paths = precompute_latents(train, self.codec, cache, device=device, include_reset=True)
        samples = TransitionWindows(train, paths, self.config, split="train", length=length)
        trainer = WorldModelTrainer(self, device=device, lr=lr)
        return trainer.fit(samples, steps=steps, batch_size=batch_size, max_seconds=max_seconds)

    def as_env(self, seed_clips, *, preview=False, **options):
        """Allow visual debugging before a checkpoint qualifies for policy training."""
        from vidyagym.train.wm.env import WorldModelEnv

        if not preview and not getattr(self.config, "outcomes_validated", False):
            raise ValueError(
                "RL requires validated reward and termination; use preview=True for inspection"
            )
        options.setdefault("mode", "scwm" if self.config.state_dim else "video")
        if options["mode"] == "state" or (
            options["mode"] == "scwm" and not self.config.state_dim
        ):
            raise ValueError(
                "Observation mode is incompatible with this image checkpoint"
            )
        return WorldModelEnv(self, seed_clips, **options)

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        # Transformers can replace entire Parameters while loading from meta.
        result = super().from_pretrained(*args, **kwargs)
        model = result[0] if isinstance(result, tuple) else result
        if model.codec is not None:
            model.codec.requires_grad_(False)
        return result

    @classmethod
    def from_dataset(cls, dataset: VidyaDataset, codec: ImageCodec, **kwargs):
        info = dataset.info
        config = cls.config_class(
            frame_hw=codec.frame_hw,
            agent_ids=info.get("agent_ids") or dataset.episodes[0]["agent_ids"],
            disc_heads=info["disc_heads"],
            disc_names=info["disc_names"],
            cont_names=info["cont_names"],
            video_fps=info.get("measured_fps") or info["video_fps"],
            **kwargs,
        )
        return cls(config, codec)
