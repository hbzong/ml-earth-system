"""Autoregressive rollout and multi-step training loss.

STUB — to be implemented by the repo owner.

Design questions to decide when implementing:

* Feed predictions back with or without gradient through earlier steps
  (full BPTT vs. detaching)?
* Loss weighting: per variable, per lead step, and latitude weights
  (``earthml.metrics.deterministic.latitude_weights``).
* Curriculum: increase ``n_steps`` during training (GraphCast: 1 → 12 steps).
"""

from __future__ import annotations

import torch
from torch import nn


def rollout(model: nn.Module, x0: torch.Tensor, n_steps: int) -> torch.Tensor:
    """Run the model autoregressively.

    Args:
        model: Maps ``(batch, history, channel, lat, lon)`` → ``(batch, channel, lat, lon)``.
        x0: ``(batch, history, channel, lat, lon)`` normalized initial states.
        n_steps: Number of 6 h steps to predict.

    Returns:
        ``(batch, n_steps, channel, lat, lon)`` normalized predictions.
    """
    raise NotImplementedError("rollout — owner implements")


def rollout_loss(
    model: nn.Module,
    batch: tuple[torch.Tensor, torch.Tensor],
    lat_weights: torch.Tensor,
    n_steps: int,
) -> torch.Tensor:
    """Multi-step training loss used as the ``Trainer`` step function.

    Args:
        model: Forecast model (see :func:`rollout`).
        batch: ``(x, y)`` with ``x: (batch, history, channel, lat, lon)`` and
            ``y: (batch, rollout_steps, channel, lat, lon)``, normalized;
            ``rollout_steps >= n_steps``.
        lat_weights: ``(lat,)`` weights with mean 1, on the model's device.
        n_steps: Number of steps to unroll for this batch.

    Returns:
        Scalar loss tensor.
    """
    raise NotImplementedError("rollout_loss — owner implements")
