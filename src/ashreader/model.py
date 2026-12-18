"""A 2.5D U-Net with a fixed central CT depth window."""
import torch
from torch import nn
from torch.nn import functional as F

DEPTH_START = 8
DEPTH_STOP = 56


def block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(4, out_channels), nn.SiLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(4, out_channels), nn.SiLU(),
    )


class InkReader(nn.Module):
    """Return one ink logit per surface-plane pixel."""

    def __init__(self):
        super().__init__()
        self.a = block(48, 24)
        self.b = block(24, 48)
        self.c = block(48, 96)
        self.d = block(144, 48)
        self.e = block(72, 24)
        self.out = nn.Conv2d(24, 1, 1)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1:] != (48, 128, 128):
            raise ValueError("Expected (batch, 48, 128, 128) CT input")
        x = (x - x.mean((1, 2, 3), keepdim=True)) / x.std((1, 2, 3), keepdim=True).clamp_min(1)
        a = self.a(x)
        b = self.b(F.max_pool2d(a, 2))
        c = self.c(F.max_pool2d(b, 2))
        d = self.d(torch.cat([b, F.interpolate(c, scale_factor=2)], 1))
        return self.out(self.e(torch.cat([a, F.interpolate(d, scale_factor=2)], 1)))[:, 0]
