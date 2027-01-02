"""UNet for one-step global weather prediction on a lat-lon grid.

Design choices:

* Padding: circular in longitude (the grid wraps), replicate in latitude. Nothing
  is exchanged across the poles, so expect larger errors at high latitudes.
* Residual output: the network predicts the normalized 6 h tendency
  ``x_{t+1} - x_t``. The last layer starts at zero, so an untrained model is
  exactly the persistence forecast.
* ``history`` input steps are folded into channels.
* Average pooling down, nearest-neighbour + convolution up. Bilinear upsampling
  is avoided because it does not wrap across the 0°/360° seam.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn


class PeriodicConv2d(nn.Module):
    """Size-preserving convolution with lat-lon aware padding.

    Args:
        in_channels: Input feature width.
        out_channels: Output feature width.
        kernel_size: Odd kernel size.
        periodic_lon: Circular padding in longitude; otherwise replicate.
    """

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int = 3, periodic_lon: bool = True
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")
        self.pad = kernel_size // 2
        self.lon_mode = "circular" if periodic_lon else "replicate"
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(batch, in_channels, lat, lon)`` → ``(batch, out_channels, lat, lon)``."""
        p = self.pad
        # F.pad order is (lon_left, lon_right, lat_low, lat_high).
        x = F.pad(x, (p, p, 0, 0), mode=self.lon_mode)
        x = F.pad(x, (0, 0, p, p), mode="replicate")
        return self.conv(x)


class ConvBlock(nn.Module):
    """Two ``conv → GroupNorm → GELU`` layers.

    Args:
        in_channels: Input feature width.
        out_channels: Output feature width.
        periodic_lon: See :class:`PeriodicConv2d`.
    """

    def __init__(self, in_channels: int, out_channels: int, periodic_lon: bool = True) -> None:
        super().__init__()
        groups = math.gcd(8, out_channels)
        self.net = nn.Sequential(
            PeriodicConv2d(in_channels, out_channels, periodic_lon=periodic_lon),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
            PeriodicConv2d(out_channels, out_channels, periodic_lon=periodic_lon),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(batch, in_channels, lat, lon)`` → ``(batch, out_channels, lat, lon)``."""
        return self.net(x)


class UNet(nn.Module):
    """Encoder-decoder CNN with skip connections.

    With the defaults, a 32×64 grid is coarsened 32×64 → 16×32 → 8×16 → 4×8
    while the feature width grows 32 → 64 → 128 → 256.

    Args:
        n_channels: Number of physical variables ``C`` (e.g. 3 for Z500/T850/T2m).
        history: Number of input time steps ``T_in``.
        base_channels: Feature width at the first level; doubles per level.
        depth: Number of down/up-sampling levels.
        periodic_lon: Use circular padding along longitude.
        residual: Predict ``x_t + f(x)`` instead of ``f(x)``.
    """

    def __init__(
        self,
        n_channels: int,
        history: int = 1,
        base_channels: int = 32,
        depth: int = 3,
        periodic_lon: bool = True,
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.depth = depth
        self.residual = residual

        widths = [base_channels * 2**level for level in range(depth + 1)]

        self.encoders = nn.ModuleList()
        width_in = n_channels * history
        for width in widths[:-1]:
            self.encoders.append(ConvBlock(width_in, width, periodic_lon))
            width_in = width
        self.bottleneck = ConvBlock(width_in, widths[-1], periodic_lon)

        # Coarse to fine: reduce width after upsampling, then merge with the skip.
        self.up_convs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for level in reversed(range(depth)):
            self.up_convs.append(
                PeriodicConv2d(widths[level + 1], widths[level], periodic_lon=periodic_lon)
            )
            self.decoders.append(ConvBlock(2 * widths[level], widths[level], periodic_lon))

        self.head = nn.Conv2d(widths[0], n_channels, kernel_size=1)
        if residual:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict the next normalized state.

        Args:
            x: ``(batch, history, channel, lat, lon)`` normalized inputs, oldest
                step first. ``lat`` and ``lon`` must be divisible by ``2**depth``.

        Returns:
            ``(batch, channel, lat, lon)`` normalized state at ``t + 6 h``.
        """
        n_lat, n_lon = x.shape[-2:]
        factor = 2**self.depth
        if n_lat % factor or n_lon % factor:
            raise ValueError(f"grid {n_lat}x{n_lon} is not divisible by 2**depth = {factor}")

        h = x.flatten(1, 2)  # (batch, history * channel, lat, lon)

        skips = []
        for encoder in self.encoders:
            h = encoder(h)
            skips.append(h)
            h = F.avg_pool2d(h, kernel_size=2)

        h = self.bottleneck(h)

        for up_conv, decoder in zip(self.up_convs, self.decoders, strict=True):
            h = up_conv(F.interpolate(h, scale_factor=2, mode="nearest"))
            h = decoder(torch.cat([h, skips.pop()], dim=1))

        out = self.head(h)
        return x[:, -1] + out if self.residual else out
