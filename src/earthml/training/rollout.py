"""Autoregressive rollout and multi-step training loss.

Design choices:

* Gradients flow through every step (full backpropagation through time), so the
  model is trained on its own, imperfect, inputs. Memory grows with ``n_steps``.
* The loss is a latitude-weighted MSE in normalized units, with equal weight for
  every variable and lead step.
* ``n_steps`` is an argument, so a curriculum (GraphCast: 1 → 12 steps) can be
  added later without changing these functions.
"""

from __future__ import annotations

import torch
from torch import nn


def rollout(model: nn.Module, x0: torch.Tensor, n_steps: int) -> torch.Tensor:
    """Run the model autoregressively.

    Args:
        model: Maps ``(batch, history, channel, lat, lon)`` → ``(batch, channel, lat, lon)``.
        x0: ``(batch, history, channel, lat, lon)`` normalized initial states,
            oldest step first.
        n_steps: Number of 6 h steps to predict.

    Returns:
        ``(batch, n_steps, channel, lat, lon)`` normalized predictions.
    """
    if n_steps < 1:
        raise ValueError(f"n_steps must be at least 1, got {n_steps}")
    window = x0
    predictions = []
    for _ in range(n_steps):
        pred = model(window)
        predictions.append(pred)
        # Slide the input window: drop the oldest state, append the prediction.
        window = torch.cat([window[:, 1:], pred.unsqueeze(1)], dim=1)
    return torch.stack(predictions, dim=1)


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
    x, y = batch
    if y.shape[1] < n_steps:
        raise ValueError(f"n_steps={n_steps} but the batch has only {y.shape[1]} target steps")
    squared_error = (rollout(model, x, n_steps) - y[:, :n_steps]) ** 2
    # (lat,) → (lat, 1) broadcasts over longitude.
    return torch.mean(squared_error * lat_weights[:, None])
