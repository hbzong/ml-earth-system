"""Wrap a trained network as a :class:`~earthml.models.baselines.Forecaster`.

Handles checkpoint loading, normalization and batching; the autoregressive
step itself is delegated to :func:`earthml.training.rollout.rollout`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import xarray as xr
from torch import nn

from earthml.data.era5 import NormStats
from earthml.models import build_model
from earthml.models.baselines import time_indices
from earthml.training.rollout import rollout
from earthml.training.trainer import resolve_device


class NeuralForecaster:
    """Forecaster backed by a trained model.

    Args:
        name: Label used in the scorecard.
        model: Network mapping ``(B, history, C, H, W)`` → ``(B, C, H, W)``.
        stats: Normalization stats used during training.
        fields: Physical-unit fields ``(time, channel, lat, lon)`` covering
            each init time and its ``history - 1`` predecessors.
        history: Number of input steps.
        device: Torch device string.
    """

    def __init__(
        self,
        name: str,
        model: nn.Module,
        stats: NormStats,
        fields: xr.DataArray,
        history: int,
        device: str = "auto",
    ) -> None:
        self.name = name
        self.device = resolve_device(device)
        self.model = model.to(self.device).eval()
        self.stats = stats
        self.fields = fields
        self._normed = stats.normalize(fields.values).astype(np.float32)
        self.history = history

    @classmethod
    def from_checkpoint(
        cls, name: str, path: Path, fields: xr.DataArray, device: str = "auto"
    ) -> NeuralForecaster:
        """Rebuild the model from a ``Trainer`` checkpoint's ``extra`` state."""
        state = torch.load(path, map_location="cpu", weights_only=False)
        extra = state["extra"]
        model = build_model(extra["model_name"], **extra["model_kwargs"])
        model.load_state_dict(state["model"])
        stats = NormStats(
            channels=extra["norm_channels"],
            mean=np.asarray(extra["norm_mean"], dtype=np.float32),
            std=np.asarray(extra["norm_std"], dtype=np.float32),
        )
        return cls(name, model, stats, fields, extra["model_kwargs"]["history"], device)

    @torch.no_grad()
    def forecast(self, init_times: np.ndarray, n_steps: int) -> np.ndarray:
        """Returns ``(n_init, n_steps, channel, lat, lon)`` in physical units."""
        idx = time_indices(self.fields, init_times)
        if (idx < self.history - 1).any():
            raise KeyError("not enough history before the first init time")
        windows = np.stack([self._normed[i - self.history + 1 : i + 1] for i in idx])
        x0 = torch.from_numpy(windows).to(self.device)
        pred = rollout(self.model, x0, n_steps).cpu().numpy()
        return self.stats.denormalize(pred)
