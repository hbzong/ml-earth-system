"""Forecast models.

Neural models share one interface so the same rollout and evaluation code
works for all of them:

    model(x: (batch, history, channel, lat, lon)) -> (batch, channel, lat, lon)

i.e. they map a short history of normalized states to the next normalized state.
"""

from __future__ import annotations

from typing import Any

from torch import nn


def build_model(name: str, **kwargs: Any) -> nn.Module:
    """Construct a neural model by name (``"unet"`` or ``"gnn"``).

    Args:
        name: Model name from the config.
        **kwargs: Constructor arguments from the config's ``model`` section.
    """
    if name == "unet":
        from earthml.models.unet import UNet

        return UNet(**kwargs)
    if name == "gnn":
        from earthml.models.gnn import GraphCastLike

        return GraphCastLike(**kwargs)
    raise ValueError(f"unknown model {name!r}; expected 'unet' or 'gnn'")
