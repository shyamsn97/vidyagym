"""TAESD decoder isolation does not require upstream MIRA or downloaded weights."""

import pytest
import torch
from diffusers import AutoencoderTiny

from examples.ror2.tune_frame_decoder import load_decoder
from vidyagym.train.wm.codecs import ImageCodec, ImageDecoder


def test_trainable_decoder_matches_reference_and_cannot_update_codec(tmp_path):
    codec = ImageCodec(AutoencoderTiny(), (32, 64), "test")
    decoder = ImageDecoder(codec)
    tokens = codec.encode(torch.rand(2, 3, 3, 32, 64))
    reference = codec.decode(tokens)
    assert not tokens.requires_grad
    pred = decoder(tokens)
    torch.testing.assert_close(pred, reference)
    pred.mean().backward()
    assert any(p.grad is not None for p in decoder.parameters())
    assert all(not p.requires_grad and p.grad is None for p in codec.parameters())
    assert {p.data_ptr() for p in decoder.parameters()}.isdisjoint(
        p.data_ptr() for p in codec.parameters()
    )
    with pytest.raises(ValueError, match="token grid"):
        decoder(tokens[:, :, :-1])
    state = dict(codec=codec.variant, grid=codec.grid_hw, weights=decoder.state_dict())
    path = tmp_path / "decoder.pt"
    torch.save(state, path)
    restored = load_decoder(codec, path)
    torch.testing.assert_close(restored(tokens), pred)
    torch.save({**state, "codec": "other"}, path)
    with pytest.raises(ValueError, match="encoder revision"):
        load_decoder(codec, path)
