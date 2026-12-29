"""UNet for one-step global weather prediction on a lat-lon grid.

STUB — to be implemented by the repo owner.

Design questions to decide when implementing:

* Longitude is periodic: circular padding in lon, zero/reflect padding in lat?
* Predict the full next state or a residual ``x_{t+1} - x_t``?
* How to fold ``history`` into channels (``history * channel`` input channels).
* 64×32 grid: how many down-sampling levels keep spatial dims integral?
"""

from __future__ import annotations

import torch
from torch import nn


class UNet(nn.Module):
    """Encoder-decoder CNN with skip connections.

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
        raise NotImplementedError("UNet.__init__ — owner implements")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict the next normalized state.

        Args:
            x: ``(batch, history, channel, lat, lon)`` normalized inputs.

        Returns:
            ``(batch, channel, lat, lon)`` normalized state at ``t + 6 h``.
        """
        raise NotImplementedError("UNet.forward — owner implements")
