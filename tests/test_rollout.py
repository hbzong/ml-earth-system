"""Tests for the autoregressive rollout, its loss, and the train → forecast path."""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr
from torch import nn
from torch.utils.data import DataLoader

from earthml.data.era5 import ERA5Dataset, NormStats
from earthml.metrics.deterministic import latitude_weights
from earthml.models.unet import UNet
from earthml.training.inference import NeuralForecaster
from earthml.training.rollout import rollout, rollout_loss
from earthml.training.trainer import Trainer, TrainerConfig


class AddConstant(nn.Module):
    """Next state = latest state + a learnable constant."""

    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = nn.Parameter(torch.tensor(value))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, -1] + self.value


class SumHistory(nn.Module):
    """Next state = sum of the two input states (Fibonacci)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, 0] + x[:, 1]


def test_rollout_feeds_back_predictions() -> None:
    x0 = torch.randn(2, 1, 3, 4, 8)
    out = rollout(AddConstant(0.5), x0, 4)
    assert out.shape == (2, 4, 3, 4, 8)
    for k in range(4):
        torch.testing.assert_close(out[:, k], x0[:, -1] + 0.5 * (k + 1))


def test_rollout_slides_history_window() -> None:
    out = rollout(SumHistory(), torch.ones(1, 2, 1, 1, 1), 5)
    assert out.flatten().tolist() == [2, 3, 5, 8, 13]


def test_loss_values(lat: np.ndarray) -> None:
    w = torch.tensor(latitude_weights(lat), dtype=torch.float32)
    x = torch.randn(2, 1, 3, 32, 64)
    y = x.expand(2, 3, 3, 32, 64)
    assert rollout_loss(AddConstant(0.0), (x, y), w, 3).item() == 0
    # Errors 1, 2 after one and two steps → mean(1, 4); the third target is unused.
    assert rollout_loss(AddConstant(1.0), (x, y), w, 2).item() == pytest.approx(2.5, rel=1e-4)


def test_loss_weights_latitude_not_longitude(lat: np.ndarray) -> None:
    w = torch.tensor(latitude_weights(lat), dtype=torch.float32)
    x = torch.zeros(1, 1, 1, 32, 64)
    y = torch.zeros(1, 1, 1, 32, 64)
    y[..., 5, :] = 1.0
    loss = rollout_loss(AddConstant(0.0), (x, y), w, 1)
    assert loss.item() == pytest.approx(w[5].item() / 32, rel=1e-5)


def test_gradient_flows_through_all_steps() -> None:
    model = AddConstant(1.0)
    x, y = torch.zeros(1, 1, 1, 4, 8), torch.zeros(1, 3, 1, 4, 8)
    rollout_loss(model, (x, y), torch.ones(4), 3).backward()
    # loss = c² (1 + 4 + 9) / 3, so d/dc = 28/3; detaching between steps gives 4.
    assert model.value.grad.item() == pytest.approx(28 / 3, rel=1e-5)


def test_invalid_steps_raise() -> None:
    x, y = torch.zeros(1, 1, 1, 4, 8), torch.zeros(1, 2, 1, 4, 8)
    with pytest.raises(ValueError, match="target steps"):
        rollout_loss(AddConstant(0.0), (x, y), torch.ones(4), 3)
    with pytest.raises(ValueError, match="at least 1"):
        rollout(AddConstant(0.0), x, 0)


def test_train_checkpoint_forecast(field_da: xr.DataArray, tmp_path: Path) -> None:
    """One short epoch, then rebuild the model from its checkpoint and forecast."""
    fields = field_da.isel(time=slice(0, 24))
    stats = NormStats(
        channels=["a", "b"],
        mean=np.zeros(2, dtype=np.float32),
        std=np.full(2, 10, dtype=np.float32),
    )
    kwargs = {"n_channels": 2, "history": 2, "base_channels": 8, "depth": 2}
    loader = DataLoader(
        ERA5Dataset(stats.normalize(fields.values), history=2, rollout_steps=2), batch_size=8
    )
    w = torch.tensor(latitude_weights(fields["lat"].values), dtype=torch.float32)
    model = UNet(**kwargs)
    trainer = Trainer(
        model,
        functools.partial(rollout_loss, lat_weights=w, n_steps=2),
        loader,
        loader,
        TrainerConfig(checkpoint_dir=tmp_path, epochs=1, device="cpu"),
        extra_state={
            "model_name": "unet",
            "model_kwargs": kwargs,
            "norm_channels": stats.channels,
            "norm_mean": stats.mean.tolist(),
            "norm_std": stats.std.tolist(),
        },
    )
    assert np.isfinite(trainer.fit()[0]["val_loss"])

    forecaster = NeuralForecaster.from_checkpoint("unet", tmp_path / "best.pt", fields, "cpu")
    forecast = forecaster.forecast(fields["time"].values[[1, 5]], 4)
    assert forecast.shape == (2, 4, 2, 32, 64)
    assert np.isfinite(forecast).all()
