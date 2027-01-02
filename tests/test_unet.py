"""Tests for the UNet: shapes, persistence start, periodicity, trainability."""

from __future__ import annotations

import pytest
import torch

from earthml.models import build_model
from earthml.models.unet import UNet


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)


@pytest.mark.parametrize("history", [1, 2])
@pytest.mark.parametrize("depth", [1, 3])
@pytest.mark.parametrize("residual", [True, False])
def test_output_shape(history: int, depth: int, residual: bool) -> None:
    model = build_model(
        "unet", n_channels=3, history=history, base_channels=8, depth=depth, residual=residual
    )
    assert model(torch.randn(2, history, 3, 32, 64)).shape == (2, 3, 32, 64)


def test_untrained_residual_model_is_persistence() -> None:
    x = torch.randn(2, 2, 3, 32, 64)
    torch.testing.assert_close(UNet(3, history=2, base_channels=8)(x), x[:, -1])


@pytest.mark.parametrize("periodic_lon", [True, False])
def test_longitude_shift_equivariance(periodic_lon: bool) -> None:
    """Rotating the globe rotates the forecast, only if padding is periodic.

    The shift is a multiple of ``2**depth`` so that it aligns with the pooling.
    """
    model = UNet(3, base_channels=8, depth=3, periodic_lon=periodic_lon, residual=False).double()
    x = torch.randn(1, 1, 3, 32, 64, dtype=torch.float64)
    shifted_output = model(x).roll(16, dims=-1)
    output_of_shifted = model(x.roll(16, dims=-1))
    assert torch.allclose(shifted_output, output_of_shifted, atol=1e-10) == periodic_lon


def test_indivisible_grid_raises() -> None:
    with pytest.raises(ValueError, match="not divisible"):
        UNet(3, base_channels=8, depth=3)(torch.randn(1, 1, 3, 30, 64))


def test_overfits_one_batch() -> None:
    model = UNet(3, base_channels=16, depth=2)
    x, y = torch.randn(2, 1, 3, 16, 32), torch.randn(2, 3, 16, 32)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    initial = torch.mean((model(x) - y) ** 2).item()
    for _ in range(200):
        loss = torch.mean((model(x) - y) ** 2)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.1 * initial
    assert all(p.grad is not None for p in model.parameters())
