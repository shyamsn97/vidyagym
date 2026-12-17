"""A frozen single-frame readout. No text generation, temporal sampling or game state."""

import hashlib

import numpy as np
import torch
from PIL import Image, ImageOps, __version__ as pillow_version

MODEL = "HuggingFaceTB/SmolVLM2-256M-Video-Instruct"
REVISION = "9cda5c165b28c68a52e9bb542d2b89f0f6963709"


def letterbox(frame):
    return ImageOps.pad(
        Image.fromarray(frame), (512, 512), method=Image.Resampling.BICUBIC, color=(128, 128, 128)
    )


class FrozenSmolVLM:
    def __init__(self, device, task):
        import transformers
        from transformers import AutoProcessor, SmolVLMForConditionalGeneration

        processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
        message = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": task}]}]
        prompt = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
        # Expand and tokenize one immutable prompt, including the single image placeholder.
        dummy = Image.new("RGB", (512, 512), (128, 128, 128))
        inputs = processor(
            text=[prompt], images=[[dummy]], return_tensors="pt", do_image_splitting=False, do_resize=False
        )
        ids = inputs.input_ids
        if (
            inputs.pixel_values.shape != (1, 1, 3, 512, 512)
            or (ids == processor.image_token_id).sum() != 64
            or ids[0, -1] == processor.image_token_id
            or not inputs.attention_mask.all()
        ):
            raise ValueError("Expected one image, 64 image tokens and an unpadded prompt suffix")
        self.device = torch.device(device)
        self.ids = ids.to(self.device)
        self.model = (
            SmolVLMForConditionalGeneration.from_pretrained(
                MODEL,
                revision=REVISION,
                dtype=torch.float32,
            )
            .eval()
            .requires_grad_(False)
            .to(self.device)
        )
        self.config = dict(
            model=MODEL,
            revision=REVISION,
            task=task,
            ids=ids[0].tolist(),
            preprocess="pad512-bicubic-128-rgb-v1",
            readout="last-prompt-token",
            width=576,
            dtype="float32",
            transformers=transformers.__version__,
            torch=str(torch.__version__),
            pillow=pillow_version,
        )

    def fingerprint(self):
        h = hashlib.sha256()
        for name, tensor in self.model.state_dict().items():
            h.update(name.encode())
            h.update(tensor.detach().contiguous().cpu().numpy().tobytes())
        return h.hexdigest()

    def prepare(self, rgb):
        if rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[-1] != 3:
            raise ValueError("Expected batched uint8 RGB")
        frames = np.stack([np.asarray(letterbox(frame)) for frame in rgb])
        pixels = torch.from_numpy(frames).to(self.device, dtype=torch.float32)
        # Pinned processor: rescale 1/255, normalize with mean=std=0.5.
        return pixels.permute(0, 3, 1, 2).unsqueeze(1).div_(127.5).sub_(1)

    @torch.no_grad()
    def forward(self, pixels):
        ids = self.ids.expand(len(pixels), -1)
        out = self.model.model(input_ids=ids, pixel_values=pixels, use_cache=False)
        return out.last_hidden_state[:, -1].float().contiguous()

    def encode(self, rgb):
        return self.forward(self.prepare(rgb)).cpu()
