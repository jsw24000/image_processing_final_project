"""CPU inference for RealESRGAN_x2plus v0.2.1, loaded only by the Stage 1 child.

Architecture reference: XPixelGroup/BasicSR, basicsr/archs/rrdbnet_arch.py.
Layer names match the official checkpoint so loading can be strict.
"""
from io import BytesIO

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _conv(inputs: int = 64, outputs: int = 64) -> nn.Conv2d:
    return nn.Conv2d(inputs, outputs, 3, padding=1)


class DenseBlock(nn.Module):
    def __init__(self):
        super().__init__()
        for i in range(5):
            self.add_module(f"conv{i + 1}", _conv(64 + 32 * i, 32 if i < 4 else 64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = x
        for conv in (self.conv1, self.conv2, self.conv3, self.conv4):
            extra = F.leaky_relu(conv(features), negative_slope=0.2)
            features = torch.cat((features, extra), dim=1)
        return x + 0.2 * self.conv5(features)


class ResidualGroup(nn.Module):
    def __init__(self):
        super().__init__()
        for i in range(1, 4):
            self.add_module(f"rdb{i}", DenseBlock())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.2 * self.rdb3(self.rdb2(self.rdb1(x)))


class RealESRGANx2(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_first = _conv(12)
        self.body = nn.Sequential(*(ResidualGroup() for _ in range(23)))
        self.conv_body = _conv()
        self.conv_up1 = _conv()
        self.conv_up2 = _conv()
        self.conv_hr = _conv()
        self.conv_last = _conv(outputs=3)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        base = self.conv_first(F.pixel_unshuffle(rgb, 2))
        x = base + self.conv_body(self.body(base))
        for conv in (self.conv_up1, self.conv_up2):
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            x = F.leaky_relu(conv(x), negative_slope=0.2, inplace=True)
        return self.conv_last(F.leaky_relu(self.conv_hr(x), negative_slope=0.2, inplace=True))


@torch.inference_mode()
def predict(rgb: np.ndarray, weights: bytes) -> np.ndarray:
    torch.set_num_threads(1)
    state = torch.load(BytesIO(weights), map_location="cpu", weights_only=True)
    model = RealESRGANx2()
    model.load_state_dict(state["params_ema"], strict=True)
    model.eval().to(memory_format=torch.channels_last)
    # Pixel unshuffle needs even dimensions. Remove only the extra right/bottom pixels.
    h, w = rgb.shape[:2]
    padded = np.pad(rgb, ((0, h % 2), (0, w % 2), (0, 0)), mode="reflect")
    tensor = torch.from_numpy(padded).float().permute(2, 0, 1)[None] / 255.0
    sr = model(tensor)[0, :, :2 * h, :2 * w]
    if not torch.isfinite(sr).all():
        raise ArithmeticError("Non-finite model output")
    return sr.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).numpy()
