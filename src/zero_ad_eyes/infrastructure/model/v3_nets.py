"""The v3 segmentation networks trained by 0A.DData's ``train_v3.py`` (MP4 follow-up).

Two pretrained encoder-decoders over the same 38-group taxonomy:

- ``unet_r34``: a U-Net decoder on a ResNet34 encoder (``segmentation-models-pytorch``);
- ``segformer_b2``: SegFormer-B2, a Mix Transformer encoder with an all-MLP decoder
  (``transformers``).

``V3SegNet`` mirrors training's ``SegModel`` wrapper exactly, so a checkpoint's
``model_state`` loads unchanged: it takes an RGB batch in the 0..255 range, applies the
ImageNet normalisation both encoders were pretrained with, pads to a multiple of 32
(both encoders downsample by 32) and returns logits at the input size. The libraries are
the optional ``v3`` extra and are imported only when such a checkpoint is loaded.
"""

from __future__ import annotations

from typing import Any

V3_ARCHS = ("unet_r34", "segformer_b2")

#: ImageNet statistics, which both pretrained encoders expect (as in train_v3.py).
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def build_v3(arch: str, *, num_classes: int, config: dict[str, Any] | None) -> Any:
    """An untrained ``V3SegNet`` of ``arch``, ready for the checkpoint's state dict."""

    import torch
    import torch.nn.functional as F

    class V3SegNet(torch.nn.Module):
        mean: torch.Tensor  # registered buffers (typed for mypy)
        std: torch.Tensor

        def __init__(self, arch: str, net: torch.nn.Module) -> None:
            super().__init__()
            self.arch, self.net = arch, net
            self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1) * 255.0)
            self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1) * 255.0)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h, w = x.shape[-2:]
            x = (x.float() - self.mean) / self.std
            ph, pw = (-h) % 32, (-w) % 32
            if ph or pw:
                x = F.pad(x, (0, pw, 0, ph), mode="replicate")
            out = self.net(pixel_values=x).logits if self.arch == "segformer_b2" else self.net(x)
            if out.shape[-2:] != x.shape[-2:]:  # SegFormer predicts at 1/4 resolution
                out = F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)
            return out[..., :h, :w]

    if arch == "unet_r34":
        import segmentation_models_pytorch as smp

        net = smp.Unet("resnet34", encoder_weights=None, classes=num_classes)
    elif arch == "segformer_b2":
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        if config is None:
            raise ValueError("a segformer_b2 checkpoint must carry its model config")
        net = SegformerForSemanticSegmentation(SegformerConfig.from_dict(config))
    else:
        raise ValueError(f"unknown v3 architecture {arch!r}; expected one of {V3_ARCHS}")
    return V3SegNet(arch, net)
